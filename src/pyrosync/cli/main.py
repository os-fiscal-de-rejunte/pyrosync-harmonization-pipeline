"""Typer + Rich command-line interface for the PyroSync harmonization pipeline."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Annotated, Literal
from uuid import uuid4

import typer
from rich import box
from rich.console import Console
from rich.table import Table

from pyrosync.application.coordination.partition_planner import iter_month_windows
from pyrosync.application.dto.requests import (
    CleanRequest,
    IngestRequest,
    ReconcileSPRequest,
    RunPipelineRequest,
)
from pyrosync.application.dto.results import (
    LayerExecutionSummary,
    PartitionCommitResult,
    PipelineRunReport,
)
from pyrosync.domain.exceptions import ConfigurationError, PyroSyncError
from pyrosync.domain.models.entities import SpatialShardSpec
from pyrosync.domain.models.enums import SensorFamily, SourceAPI
from pyrosync.infrastructure.config.container import PyroSyncContainer, build_container
from pyrosync.infrastructure.persistence.postgres_sink import (
    PostgresMedallionSink,
    sync_layer_from_repository,
)
from pyrosync.infrastructure.persistence.selective_hot_sink import sync_hot_gold_from_repository

app = typer.Typer(
    name="pyrosync",
    no_args_is_help=True,
    help="Harmonized NASA MODIS and VIIRS active fire, meteorology, and fuel Medallion pipeline.",
)
_console = Console()
_err_console = Console(stderr=True)


def _parse_date(raw: str, flag_name: str) -> date:
    try:
        return date.fromisoformat(raw.strip())
    except ValueError as exc:
        raise typer.BadParameter(f"Invalid ISO date for {flag_name}: {raw!r}") from exc


def _parse_date_range(start_raw: str, end_raw: str) -> tuple[date, date]:
    start = _parse_date(start_raw, "--start-date")
    end = _parse_date(end_raw, "--end-date")
    if start > end:
        raise typer.BadParameter(f"--start-date ({start}) must not exceed --end-date ({end})")
    return start, end


def _validate_spatial_strategy(
    value: str | None,
) -> Literal["st_dbscan", "h3_grid", "unclustered"] | None:
    if value is None:
        return None
    normalized = value.strip().lower()
    if normalized == "st_dbscan":
        return "st_dbscan"
    if normalized == "h3_grid":
        return "h3_grid"
    if normalized == "unclustered":
        return "unclustered"
    raise typer.BadParameter(
        f"Unsupported --spatial-strategy={value!r}; choose 'st_dbscan', 'h3_grid', or 'unclustered'"
    )


def _render_layer_summary(summary: LayerExecutionSummary) -> None:
    table = Table(title=f"PyroSync {summary.layer.upper()} Summary", box=box.SIMPLE)
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("Units Succeeded", str(summary.units_succeeded))
    table.add_row("Units Failed", str(summary.units_failed))
    table.add_row("Units Skipped", str(summary.units_skipped))
    table.add_row("Rows Written", str(summary.total_rows_written))
    table.add_row("Quarantined Rows", str(summary.total_quarantined_rows))
    table.add_row("Duration (s)", f"{summary.duration_seconds:.3f}")
    _console.print(table)
    if summary.errors:
        for err in summary.errors:
            _err_console.print(f"[red]Error:[/red] {err}")


def _render_pipeline_report(report: PipelineRunReport) -> None:
    table = Table(title=f"PyroSync Run Report ({report.run_id})", box=box.SIMPLE)
    table.add_column("Layer")
    table.add_column("Succeeded", justify="right")
    table.add_column("Failed", justify="right")
    table.add_column("Skipped", justify="right")
    table.add_column("Rows Written", justify="right")
    table.add_column("Quarantined", justify="right")
    table.add_column("Duration (s)", justify="right")
    summaries = (
        (report.bronze, report.silver, report.gold, report.ml_features)
        if report.ml_features is not None
        else (report.bronze, report.silver, report.gold)
    )
    for summary in summaries:
        table.add_row(
            summary.layer,
            str(summary.units_succeeded),
            str(summary.units_failed),
            str(summary.units_skipped),
            str(summary.total_rows_written),
            str(summary.total_quarantined_rows),
            f"{summary.duration_seconds:.3f}",
        )
    _console.print(table)
    if report.errors:
        for err in report.errors:
            _err_console.print(f"[red]Error:[/red] {err}")


def _resolve_target_shards(
    container: PyroSyncContainer,
    *,
    is_global: bool,
    shard: Sequence[str] | None,
    aoi_preset: Sequence[str] | None,
) -> tuple[tuple[SpatialShardSpec, ...], tuple[str, ...]]:
    if is_global and (shard or aoi_preset):
        raise ConfigurationError("--global cannot be combined with --shard or --aoi-preset")
    if is_global:
        all_shards = container.shard_registry.all_land_shards()
        return all_shards, tuple(s.shard_id for s in all_shards)
    if not shard and not aoi_preset:
        return container.shards, tuple(s.shard_id for s in container.shards)

    preset_shards_by_id = {s.shard_id: s for s in container.shards}
    resolved_by_id: dict[str, SpatialShardSpec] = {}
    for sid in shard or ():
        spec = preset_shards_by_id.get(sid)
        if spec is None:
            spec = container.shard_registry.get_shard(sid)
        resolved_by_id[spec.shard_id] = spec
    for preset_name in aoi_preset or ():
        preset = container.aoi_presets.get(preset_name)
        if preset is None:
            raise ConfigurationError(
                f"Unknown aoi_preset requested: {preset_name!r}; "
                f"available: {sorted(container.aoi_presets)}"
            )
        for spec in container.shard_registry.shards_for_preset(preset):
            resolved_by_id[spec.shard_id] = spec
    ordered = tuple(resolved_by_id.values())
    return ordered, tuple(s.shard_id for s in ordered)


async def _run_with_container[T](
    *,
    data_dir: Path | None,
    config_dir: Path | None,
    require_credentials: bool,
    spatial_strategy: Literal["st_dbscan", "h3_grid", "unclustered"] | None,
    fn: Callable[[PyroSyncContainer], Awaitable[T]],
    hot_window_days: int | None = None,
    recreate_on_schema_drift: bool = False,
) -> T:
    container = build_container(
        data_dir=data_dir,
        config_dir=config_dir,
        spatial_strategy=spatial_strategy,
        require_credentials=require_credentials,
        hot_window_days=hot_window_days,
        recreate_on_schema_drift=recreate_on_schema_drift,
    )
    try:
        return await fn(container)
    finally:
        await container.aclose()


def _execute_cli(coro: Awaitable[int]) -> None:
    async def _runner() -> int:
        return await coro

    try:
        exit_code = asyncio.run(_runner())
    except PyroSyncError as exc:
        _err_console.print(f"[red]PyroSync error:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    if exit_code != 0:
        raise typer.Exit(code=exit_code)


@app.command("ingest")
def ingest(
    start_date: Annotated[
        str, typer.Option("--start-date", help="Inclusive start date YYYY-MM-DD.")
    ],
    end_date: Annotated[str, typer.Option("--end-date", help="Inclusive end date YYYY-MM-DD.")],
    shard: Annotated[
        list[str] | None, typer.Option("--shard", help="Target shard_id filter.")
    ] = None,
    aoi_preset: Annotated[
        list[str] | None, typer.Option("--aoi-preset", help="Target AOI preset key filter.")
    ] = None,
    is_global: Annotated[
        bool, typer.Option("--global/--no-global", help="Fan out across all planetary land shards.")
    ] = False,
    source_api: Annotated[
        list[SourceAPI] | None, typer.Option("--source-api", help="NASA SourceAPI filter.")
    ] = None,
    include_static: Annotated[
        bool, typer.Option("--include-static/--no-include-static", help="Include AppEEARS static.")
    ] = True,
    force_reingest_sp: Annotated[
        bool, typer.Option("--force-reingest-sp", help="Force re-ingest finalized SP partitions.")
    ] = False,
    fail_fast: Annotated[
        bool, typer.Option("--fail-fast", help="Abort immediately on first unit failure.")
    ] = False,
    data_dir: Annotated[
        Path | None, typer.Option("--data-dir", help="Override lakehouse root directory.")
    ] = None,
    config_dir: Annotated[
        Path | None, typer.Option("--config-dir", help="Override YAML configs directory.")
    ] = None,
) -> None:
    """Ingests partitioned NASA Bronze datasets and commits atomic Parquet + SQLite state."""
    start, end = _parse_date_range(start_date, end_date)
    apis = tuple(source_api) if source_api else ()
    needs_firms = (not apis) or (SourceAPI.FIRMS in apis)

    async def _action(container: PyroSyncContainer) -> int:
        _, target_ids = _resolve_target_shards(
            container, is_global=is_global, shard=shard, aoi_preset=aoi_preset
        )
        req_shards = () if is_global else (target_ids if (shard or aoi_preset) else ())
        summary = await container.bronze_ingestion.execute(
            IngestRequest(
                start_date=start,
                end_date=end,
                shard_ids=req_shards,
                source_apis=apis,
                include_static=include_static,
                force_reingest_sp=force_reingest_sp,
                global_fanout=is_global,
            ),
            fail_fast=fail_fast or container.settings.fail_fast,
        )
        _render_layer_summary(summary)
        return 0 if summary.units_failed == 0 else 1

    _execute_cli(
        _run_with_container(
            data_dir=data_dir,
            config_dir=config_dir,
            require_credentials=needs_firms,
            spatial_strategy=None,
            fn=_action,
        )
    )


@app.command("clean")
def clean(
    start_date: Annotated[
        str, typer.Option("--start-date", help="Inclusive start date YYYY-MM-DD.")
    ],
    end_date: Annotated[str, typer.Option("--end-date", help="Inclusive end date YYYY-MM-DD.")],
    shard: Annotated[
        list[str] | None, typer.Option("--shard", help="Target shard_id filter.")
    ] = None,
    aoi_preset: Annotated[
        list[str] | None, typer.Option("--aoi-preset", help="Target AOI preset key filter.")
    ] = None,
    is_global: Annotated[
        bool, typer.Option("--global/--no-global", help="Clean all planetary land shards.")
    ] = False,
    dataset: Annotated[
        list[str] | None,
        typer.Option("--dataset", help="Silver dataset key (firms, masks, weather, land)."),
    ] = None,
    data_dir: Annotated[
        Path | None, typer.Option("--data-dir", help="Override lakehouse root directory.")
    ] = None,
    config_dir: Annotated[
        Path | None, typer.Option("--config-dir", help="Override YAML configs directory.")
    ] = None,
) -> None:
    """Validates and standardizes Bronze Parquet partitions into Silver + Quarantine."""
    start, end = _parse_date_range(start_date, end_date)

    async def _action(container: PyroSyncContainer) -> int:
        _, target_ids = _resolve_target_shards(
            container, is_global=is_global, shard=shard, aoi_preset=aoi_preset
        )
        summary = container.silver_cleaning.execute(
            CleanRequest(
                start_date=start,
                end_date=end,
                shard_ids=target_ids,
                datasets=tuple(dataset) if dataset else (),
            )
        )
        _render_layer_summary(summary)
        return 0 if summary.units_failed == 0 else 1

    _execute_cli(
        _run_with_container(
            data_dir=data_dir,
            config_dir=config_dir,
            require_credentials=False,
            spatial_strategy=None,
            fn=_action,
        )
    )


@app.command("harmonize")
def harmonize(
    start_date: Annotated[
        str, typer.Option("--start-date", help="Inclusive start date YYYY-MM-DD.")
    ],
    end_date: Annotated[str, typer.Option("--end-date", help="Inclusive end date YYYY-MM-DD.")],
    shard: Annotated[
        list[str] | None, typer.Option("--shard", help="Target shard_id filter.")
    ] = None,
    aoi_preset: Annotated[
        list[str] | None, typer.Option("--aoi-preset", help="Target AOI preset key filter.")
    ] = None,
    is_global: Annotated[
        bool, typer.Option("--global/--no-global", help="Harmonize all planetary land shards.")
    ] = False,
    effective_cutoff_date: Annotated[
        str | None,
        typer.Option("--effective-cutoff-date", help="Inclusive cutoff date YYYY-MM-DD."),
    ] = None,
    spatial_strategy: Annotated[
        str | None,
        typer.Option(
            "--spatial-strategy",
            help="Override clustering strategy (st_dbscan|h3_grid|unclustered).",
        ),
    ] = None,
    data_dir: Annotated[
        Path | None, typer.Option("--data-dir", help="Override lakehouse root directory.")
    ] = None,
    config_dir: Annotated[
        Path | None, typer.Option("--config-dir", help="Override YAML configs directory.")
    ] = None,
) -> None:
    """Builds Gold Star/Snowflake dimensions and harmonized fact tables from Silver."""
    start, end = _parse_date_range(start_date, end_date)
    cutoff = (
        _parse_date(effective_cutoff_date, "--effective-cutoff-date")
        if effective_cutoff_date
        else end
    )
    strategy = _validate_spatial_strategy(spatial_strategy)

    async def _action(container: PyroSyncContainer) -> int:
        target_shards, target_ids = _resolve_target_shards(
            container, is_global=is_global, shard=shard, aoi_preset=aoi_preset
        )

        run_id = f"gold-{uuid4().hex[:12]}"
        container.gold_dimensions.seed_conformed_dimensions(
            shards=target_shards,
            sensors=container.sensors,
            start_year=start.year,
            end_year=end.year,
            run_id=run_id,
        )
        container.gold_dimensions.refresh_h3_cell_biomes(list(target_ids), run_id)

        known_shard_ids = (
            {s.shard_id for s in target_shards}
            | {s.shard_id for s in container.shards}
            | {s.shard_id for s in container.shard_registry.all_land_shards()}
        )
        all_families = sorted({s.sensor_family for s in container.sensors}, key=lambda f: f.value)
        shard_cutoffs_map = container.watermark_service.finalized_cutoffs_for_shards(
            sorted(known_shard_ids), all_families
        )

        commits: list[PartitionCommitResult] = []
        total_rows = 0
        units = 0
        month_scopes = iter_month_windows(start, end)
        built_dims: set[tuple[str, int, int]] = set()
        dirty_neighbors: set[tuple[str, int, int]] = set()
        owner_refresh: dict[str, set[int]] = {}

        def _record_gold_commits(sid: str, yr: int, mo: int, det_r: int, grid_r: int) -> None:
            nonlocal total_rows
            part_key = f"shard_id={sid}/year={yr}/month={mo}"
            commits.append(PartitionCommitResult("fact_fire_detections", part_key, det_r))
            commits.append(PartitionCommitResult("fact_grid_daily_fire_state", part_key, grid_r))
            total_rows += det_r + grid_r

        for sid in target_ids:
            sp_cutoffs = shard_cutoffs_map[sid]
            for year, month, _ in month_scopes:
                container.gold_dimensions.build_partition_dimensions(sid, year, month, run_id)
                built_dims.add((sid, year, month))
                gold_res = container.gold_harmonization.build_partition(
                    shard_id=sid,
                    year=year,
                    month=month,
                    sp_cutoffs=sp_cutoffs,
                    effective_cutoff_date=cutoff,
                    run_id=run_id,
                    propagate_neighbors=True,
                    neighbor_sp_cutoffs=shard_cutoffs_map,
                )
                for nb_id in gold_res.dirty_neighbor_shards:
                    if nb_id in known_shard_ids:
                        dirty_neighbors.add((nb_id, year, month))
                for own_id in gold_res.touched_owner_shards:
                    if own_id in known_shard_ids:
                        owner_refresh.setdefault(own_id, set()).update(gold_res.affected_years)
                _record_gold_commits(sid, year, month, gold_res.det_rows, gold_res.grid_rows)
                units += 1

        for nb_id, year, month in sorted(dirty_neighbors):
            if (nb_id, year, month) not in built_dims:
                container.gold_dimensions.build_partition_dimensions(nb_id, year, month, run_id)
                built_dims.add((nb_id, year, month))
            nb_res = container.gold_harmonization.build_partition(
                shard_id=nb_id,
                year=year,
                month=month,
                sp_cutoffs=shard_cutoffs_map[nb_id],
                effective_cutoff_date=cutoff,
                run_id=run_id,
                propagate_neighbors=False,
                neighbor_sp_cutoffs=shard_cutoffs_map,
            )
            for own_id in nb_res.touched_owner_shards:
                if own_id in known_shard_ids:
                    owner_refresh.setdefault(own_id, set()).update(nb_res.affected_years)
            _record_gold_commits(nb_id, year, month, nb_res.det_rows, nb_res.grid_rows)

        for own_id, yrs in sorted(owner_refresh.items()):
            container.gold_harmonization.reconcile_event_owners([own_id], sorted(yrs), run_id)

        _render_layer_summary(
            LayerExecutionSummary(
                layer="gold",
                units_succeeded=units,
                total_rows_written=total_rows,
                commits=tuple(commits),
            )
        )
        return 0

    _execute_cli(
        _run_with_container(
            data_dir=data_dir,
            config_dir=config_dir,
            require_credentials=False,
            spatial_strategy=strategy,
            fn=_action,
        )
    )


@app.command("reconcile-sp")
def reconcile_sp(
    shard: Annotated[
        list[str] | None, typer.Option("--shard", help="Target shard_id filter.")
    ] = None,
    aoi_preset: Annotated[
        list[str] | None, typer.Option("--aoi-preset", help="Target AOI preset key filter.")
    ] = None,
    is_global: Annotated[
        bool, typer.Option("--global/--no-global", help="Reconcile all planetary land shards.")
    ] = False,
    lookback_days: Annotated[
        int, typer.Option("--lookback-days", min=1, help="Backfill lookback days if unseeded.")
    ] = 120,
    as_of_date: Annotated[
        str | None, typer.Option("--as-of-date", help="Optional override date YYYY-MM-DD.")
    ] = None,
    data_dir: Annotated[
        Path | None, typer.Option("--data-dir", help="Override lakehouse root directory.")
    ] = None,
    config_dir: Annotated[
        Path | None, typer.Option("--config-dir", help="Override YAML configs directory.")
    ] = None,
) -> None:
    """Reconciles newly finalized NASA Science Quality (SP) data over NRT partitions."""
    parsed_as_of = _parse_date(as_of_date, "--as-of-date") if as_of_date else None

    async def _action(container: PyroSyncContainer) -> int:
        _, target_ids = _resolve_target_shards(
            container, is_global=is_global, shard=shard, aoi_preset=aoi_preset
        )
        req_shards = () if is_global else (target_ids if (shard or aoi_preset) else ())
        summary = await container.sp_backfill_reconciler.reconcile(
            ReconcileSPRequest(
                shard_ids=req_shards,
                lookback_days=lookback_days,
                as_of_date=parsed_as_of,
                global_fanout=is_global,
            )
        )
        _render_layer_summary(summary)
        return 0 if summary.units_failed == 0 else 1

    _execute_cli(
        _run_with_container(
            data_dir=data_dir,
            config_dir=config_dir,
            require_credentials=True,
            spatial_strategy=None,
            fn=_action,
        )
    )


@app.command("run-all")
def run_all(
    start_date: Annotated[
        str, typer.Option("--start-date", help="Inclusive start date YYYY-MM-DD.")
    ],
    end_date: Annotated[str, typer.Option("--end-date", help="Inclusive end date YYYY-MM-DD.")],
    shard: Annotated[
        list[str] | None, typer.Option("--shard", help="Target shard_id filter.")
    ] = None,
    aoi_preset: Annotated[
        list[str] | None, typer.Option("--aoi-preset", help="Target AOI preset key filter.")
    ] = None,
    is_global: Annotated[
        bool, typer.Option("--global/--no-global", help="Fan out across all planetary land shards.")
    ] = False,
    source_api: Annotated[
        list[SourceAPI] | None, typer.Option("--source-api", help="NASA SourceAPI filter.")
    ] = None,
    include_static: Annotated[
        bool, typer.Option("--include-static/--no-include-static", help="Include AppEEARS static.")
    ] = True,
    fail_fast: Annotated[
        bool, typer.Option("--fail-fast", help="Abort immediately on first unit failure.")
    ] = False,
    effective_cutoff_date: Annotated[
        str | None,
        typer.Option("--effective-cutoff-date", help="Inclusive cutoff date YYYY-MM-DD."),
    ] = None,
    spatial_strategy: Annotated[
        str | None,
        typer.Option(
            "--spatial-strategy",
            help="Override clustering strategy (st_dbscan|h3_grid|unclustered).",
        ),
    ] = None,
    hot_window_days: Annotated[
        int | None,
        typer.Option("--hot-window-days", min=1, help="Override bounded SQL hot-tier window days."),
    ] = None,
    data_dir: Annotated[
        Path | None, typer.Option("--data-dir", help="Override lakehouse root directory.")
    ] = None,
    config_dir: Annotated[
        Path | None, typer.Option("--config-dir", help="Override YAML configs directory.")
    ] = None,
) -> None:
    """Runs the complete Bronze -> Silver -> Gold -> ML Medallion pipeline end-to-end."""
    start, end = _parse_date_range(start_date, end_date)
    cutoff = (
        _parse_date(effective_cutoff_date, "--effective-cutoff-date")
        if effective_cutoff_date
        else None
    )
    strategy = _validate_spatial_strategy(spatial_strategy)
    apis = tuple(source_api) if source_api else ()
    needs_firms = (not apis) or (SourceAPI.FIRMS in apis)

    async def _action(container: PyroSyncContainer) -> int:
        _, target_ids = _resolve_target_shards(
            container, is_global=is_global, shard=shard, aoi_preset=aoi_preset
        )
        req_shards = () if is_global else (target_ids if (shard or aoi_preset) else ())
        report = await container.pipeline_runner.run(
            RunPipelineRequest(
                start_date=start,
                end_date=end,
                shard_ids=req_shards,
                source_apis=apis,
                include_static=include_static,
                fail_fast=fail_fast or container.settings.fail_fast,
                effective_cutoff_date=cutoff,
                global_fanout=is_global,
            )
        )
        _render_pipeline_report(report)
        return 0 if report.succeeded else 1

    _execute_cli(
        _run_with_container(
            data_dir=data_dir,
            config_dir=config_dir,
            require_credentials=needs_firms,
            spatial_strategy=strategy,
            hot_window_days=hot_window_days,
            fn=_action,
        )
    )


@app.command("inspect-watermarks")
def inspect_watermarks(
    shard: Annotated[
        list[str] | None, typer.Option("--shard", help="Target shard_id filter.")
    ] = None,
    aoi_preset: Annotated[
        list[str] | None, typer.Option("--aoi-preset", help="Target AOI preset key filter.")
    ] = None,
    is_global: Annotated[
        bool, typer.Option("--global/--no-global", help="Inspect all planetary land shards.")
    ] = False,
    data_dir: Annotated[
        Path | None, typer.Option("--data-dir", help="Override lakehouse root directory.")
    ] = None,
    config_dir: Annotated[
        Path | None, typer.Option("--config-dir", help="Override YAML configs directory.")
    ] = None,
) -> None:
    """Inspects persisted SQLite WAL SP and NRT partition watermarks."""

    async def _action(container: PyroSyncContainer) -> int:
        _, target_ids = _resolve_target_shards(
            container, is_global=is_global, shard=shard, aoi_preset=aoi_preset
        )

        table = Table(title="PyroSync Partition Watermarks", box=box.SIMPLE)
        table.add_column("Shard")
        table.add_column("Sensor Family")
        table.add_column("SP Finalized")
        table.add_column("NRT Watermark")
        table.add_column("Max SP Avail")
        table.add_column("Updated At UTC")

        for sid in target_ids:
            for family in SensorFamily:
                wm = container.checkpoint_store.get_watermark(family, sid)
                table.add_row(
                    sid,
                    family.value,
                    wm.sp_finalized_watermark.isoformat()
                    if wm and wm.sp_finalized_watermark
                    else "-",
                    wm.nrt_watermark.isoformat() if wm and wm.nrt_watermark else "-",
                    wm.last_availability_max_sp.isoformat()
                    if wm and wm.last_availability_max_sp
                    else "-",
                    wm.updated_at_utc.isoformat() if wm else "-",
                )
        _console.print(table)
        return 0

    _execute_cli(
        _run_with_container(
            data_dir=data_dir,
            config_dir=config_dir,
            require_credentials=False,
            spatial_strategy=None,
            fn=_action,
        )
    )


def _resolve_sync_layers(raw_layer: str) -> tuple[Literal["bronze", "silver", "gold"], ...]:
    normalized = raw_layer.strip().lower()
    if normalized == "all":
        return ("bronze", "silver", "gold")
    if normalized == "bronze":
        return ("bronze",)
    if normalized == "silver":
        return ("silver",)
    if normalized == "gold":
        return ("gold",)
    raise typer.BadParameter(
        f"Unsupported --layer={raw_layer!r}; choose 'bronze', 'silver', 'gold', or 'all'"
    )


@app.command("seed-shards")
def seed_shards(
    rebuild: Annotated[
        bool,
        typer.Option("--rebuild", help="Force regeneration of land shard and tile map caches."),
    ] = False,
    data_dir: Annotated[
        Path | None, typer.Option("--data-dir", help="Override lakehouse root directory.")
    ] = None,
    config_dir: Annotated[
        Path | None, typer.Option("--config-dir", help="Override YAML configs directory.")
    ] = None,
) -> None:
    """Materializes planetary land-bearing H3 shard topology and MODIS Sinusoidal tile maps."""

    async def _action(container: PyroSyncContainer) -> int:
        registry = container.shard_registry
        shards = (
            registry.build_and_save()
            if rebuild and hasattr(registry, "build_and_save")
            else registry.all_land_shards()
        )
        polar_count = sum(1 for s in shards if s.is_polar_ice)
        tile_count = len({tid for s in shards for tid in s.intersecting_tile_ids})
        table = Table(title="PyroSync Planetary Land Shards", box=box.SIMPLE)
        table.add_column("Metric")
        table.add_column("Value", justify="right")
        table.add_row("Land Shards", str(len(shards)))
        table.add_row("Polar-Ice Shards", str(polar_count))
        table.add_row("Sinusoidal Tiles Covered", str(tile_count))
        table.add_row("AOI Presets", str(len(container.aoi_presets)))
        _console.print(table)
        return 0

    _execute_cli(
        _run_with_container(
            data_dir=data_dir,
            config_dir=config_dir,
            require_credentials=False,
            spatial_strategy=None,
            fn=_action,
        )
    )


@app.command("build-ml-features")
def build_ml_features(
    start_date: Annotated[
        str, typer.Option("--start-date", help="Inclusive start date YYYY-MM-DD.")
    ],
    end_date: Annotated[str, typer.Option("--end-date", help="Inclusive end date YYYY-MM-DD.")],
    shard: Annotated[
        list[str] | None, typer.Option("--shard", help="Target shard_id filter.")
    ] = None,
    aoi_preset: Annotated[
        list[str] | None, typer.Option("--aoi-preset", help="Target AOI preset key filter.")
    ] = None,
    is_global: Annotated[
        bool, typer.Option("--global/--no-global", help="Build ML features across all land shards.")
    ] = False,
    data_dir: Annotated[
        Path | None, typer.Option("--data-dir", help="Override lakehouse root directory.")
    ] = None,
    config_dir: Annotated[
        Path | None, typer.Option("--config-dir", help="Override YAML configs directory.")
    ] = None,
) -> None:
    """Assembles causal monthly Gold ML grid features across target shards and months."""
    start, end = _parse_date_range(start_date, end_date)
    month_scopes = iter_month_windows(start, end)

    async def _action(container: PyroSyncContainer) -> int:
        _, target_ids = _resolve_target_shards(
            container, is_global=is_global, shard=shard, aoi_preset=aoi_preset
        )
        run_id = f"ml-features-{uuid4().hex[:12]}"
        commits: list[PartitionCommitResult] = []
        total_rows = 0
        for sid in target_ids:
            for year, month, _ in month_scopes:
                rows = container.gold_ml_features.build_month_features(sid, year, month, run_id)
                commits.append(
                    PartitionCommitResult(
                        "ml_grid_daily_features",
                        f"shard_id={sid}/year={year}/month={month}",
                        rows,
                    )
                )
                total_rows += rows
        _render_layer_summary(
            LayerExecutionSummary(
                layer="ml_features",
                units_succeeded=len(commits),
                total_rows_written=total_rows,
                commits=tuple(commits),
            )
        )
        return 0

    _execute_cli(
        _run_with_container(
            data_dir=data_dir,
            config_dir=config_dir,
            require_credentials=False,
            spatial_strategy=None,
            fn=_action,
        )
    )


@app.command("build-training-set")
def build_training_set(
    year: Annotated[
        int, typer.Option("--year", min=2000, max=2100, help="Calendar year to sample.")
    ],
    shard: Annotated[
        list[str] | None, typer.Option("--shard", help="Target shard_id filter.")
    ] = None,
    aoi_preset: Annotated[
        list[str] | None, typer.Option("--aoi-preset", help="Target AOI preset key filter.")
    ] = None,
    is_global: Annotated[
        bool, typer.Option("--global/--no-global", help="Sample across all planetary land shards.")
    ] = False,
    seed: Annotated[int, typer.Option("--seed", help="Stratified negative sampling seed.")] = 42,
    data_dir: Annotated[
        Path | None, typer.Option("--data-dir", help="Override lakehouse root directory.")
    ] = None,
    config_dir: Annotated[
        Path | None, typer.Option("--config-dir", help="Override YAML configs directory.")
    ] = None,
) -> None:
    """Materializes SP-strict stratified ml_training_samples for model fitting."""

    async def _action(container: PyroSyncContainer) -> int:
        _, target_ids = _resolve_target_shards(
            container, is_global=is_global, shard=shard, aoi_preset=aoi_preset
        )
        run_id = f"ml-train-{uuid4().hex[:12]}"
        rows = container.gold_ml_features.build_training_samples(
            target_ids, year, run_id, seed=seed
        )
        _render_layer_summary(
            LayerExecutionSummary(
                layer="ml_training_samples",
                units_succeeded=1,
                total_rows_written=rows,
                commits=(
                    PartitionCommitResult("ml_training_samples", f"year={year}", rows_written=rows),
                ),
            )
        )
        return 0

    _execute_cli(
        _run_with_container(
            data_dir=data_dir,
            config_dir=config_dir,
            require_credentials=False,
            spatial_strategy=None,
            fn=_action,
        )
    )


@app.command("sync-db")
def sync_db(
    layer: Annotated[
        str,
        typer.Option(
            "--layer",
            help=(
                "Medallion layer to sync: 'gold' (bounded hot default), 'bronze', 'silver', "
                "or 'all'."
            ),
        ),
    ] = "gold",
    force_cold_sync: Annotated[
        bool,
        typer.Option(
            "--force-cold-sync",
            help="Allow mirroring cold Bronze/Silver/full-Gold tables into SQL.",
        ),
    ] = False,
    hot_window_days: Annotated[
        int | None,
        typer.Option("--hot-window-days", min=1, help="Override bounded SQL hot-tier window days."),
    ] = None,
    as_of_date: Annotated[
        str | None,
        typer.Option("--as-of-date", help="Reference date YYYY-MM-DD for hot window & TTL prune."),
    ] = None,
    prune_expired: Annotated[
        bool,
        typer.Option(
            "--prune-expired/--no-prune-expired",
            help="Enforce SQL DELETE TTL pruning on expired hot Gold windows.",
        ),
    ] = True,
    recreate_on_schema_drift: Annotated[
        bool,
        typer.Option(
            "--recreate-on-schema-drift",
            help="Drop and recreate SQL tables whose columns drifted from Arrow contracts.",
        ),
    ] = False,
    data_dir: Annotated[
        Path | None, typer.Option("--data-dir", help="Override lakehouse root directory.")
    ] = None,
    config_dir: Annotated[
        Path | None, typer.Option("--config-dir", help="Override YAML configs directory.")
    ] = None,
) -> None:
    """Synchronizes bounded hot Gold (or forced cold layers) to PostgreSQL/Neon."""
    target_layers = _resolve_sync_layers(layer)
    parsed_as_of = _parse_date(as_of_date, "--as-of-date") if as_of_date else None

    async def _action(container: PyroSyncContainer) -> int:
        if any(lyr in {"bronze", "silver"} for lyr in target_layers) and not force_cold_sync:
            raise ConfigurationError(
                "Refusing to sync cold 'bronze'/'silver' layer to hot PostgreSQL without "
                "--force-cold-sync (use default --layer gold)"
            )
        if container.db_sink is None:
            raise ConfigurationError(
                "DATABASE_URL environment variable or .env setting is required for sync-db"
            )
        effective_as_of = parsed_as_of or datetime.now(UTC).date()
        repos = {
            "bronze": container.bronze_repo,
            "silver": container.silver_repo,
            "gold": container.gold_repo,
        }
        table = Table(title="PyroSync PostgreSQL Sync Summary", box=box.SIMPLE)
        table.add_column("Layer")
        table.add_column("Dataset")
        table.add_column("Rows Synced", justify="right")

        if force_cold_sync:
            for layer_name in target_layers:
                counts = sync_layer_from_repository(
                    layer_name, repos[layer_name], container.db_sink
                )
                for ds_name, count in counts.items():
                    table.add_row(layer_name, ds_name, str(count))
        else:
            counts = sync_hot_gold_from_repository(
                container.gold_repo,
                container.db_sink,
                container.hot_policy,
                as_of_date=effective_as_of,
                force_cold_sync=False,
            )
            for ds_name, count in counts.items():
                table.add_row("gold", ds_name, str(count))
            if prune_expired and isinstance(container.db_sink, PostgresMedallionSink):
                settings = container.settings
                det_d = hot_window_days or settings.hot_window_detections_days
                evt_d = hot_window_days or settings.hot_window_events_days
                grid_d = hot_window_days or settings.hot_window_grid_alerts_days
                fc_d = hot_window_days or settings.hot_window_forecasts_days
                pruned = container.db_sink.prune_expired_hot_windows(
                    effective_as_of,
                    detections_days=det_d,
                    events_days=evt_d,
                    grid_alerts_days=grid_d,
                    forecasts_days=fc_d,
                )
                for ds_name, count in pruned.items():
                    table.add_row("gold-ttl-prune", ds_name, str(count))
        _console.print(table)
        return 0

    _execute_cli(
        _run_with_container(
            data_dir=data_dir,
            config_dir=config_dir,
            require_credentials=False,
            spatial_strategy=None,
            hot_window_days=hot_window_days,
            recreate_on_schema_drift=recreate_on_schema_drift,
            fn=_action,
        )
    )


if __name__ == "__main__":
    app()
