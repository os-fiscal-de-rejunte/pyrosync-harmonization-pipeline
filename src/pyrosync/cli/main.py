"""Typer + Rich command-line interface for the PyroSync harmonization pipeline."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from datetime import date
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
from pyrosync.domain.models.enums import SensorFamily, SourceAPI
from pyrosync.infrastructure.config.container import PyroSyncContainer, build_container
from pyrosync.infrastructure.persistence.postgres_sink import sync_layer_from_repository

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
    for summary in (report.bronze, report.silver, report.gold):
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


async def _run_with_container[T](
    *,
    data_dir: Path | None,
    config_dir: Path | None,
    require_credentials: bool,
    spatial_strategy: Literal["st_dbscan", "h3_grid", "unclustered"] | None,
    fn: Callable[[PyroSyncContainer], Awaitable[T]],
) -> T:
    container = build_container(
        data_dir=data_dir,
        config_dir=config_dir,
        spatial_strategy=spatial_strategy,
        require_credentials=require_credentials,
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
        summary = await container.bronze_ingestion.execute(
            IngestRequest(
                start_date=start,
                end_date=end,
                shard_ids=tuple(shard) if shard else (),
                source_apis=apis,
                include_static=include_static,
                force_reingest_sp=force_reingest_sp,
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
        summary = container.silver_cleaning.execute(
            CleanRequest(
                start_date=start,
                end_date=end,
                shard_ids=tuple(shard) if shard else (),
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
        shards_by_id = {s.shard_id: s for s in container.shards}
        target_ids: Sequence[str] = tuple(shard) if shard else tuple(shards_by_id.keys())
        target_shards = []
        for sid in target_ids:
            if sid not in shards_by_id:
                raise ConfigurationError(f"Unknown shard_id requested: {sid!r}")
            target_shards.append(shards_by_id[sid])

        run_id = f"gold-{uuid4().hex[:12]}"
        container.gold_dimensions.seed_conformed_dimensions(
            shards=target_shards,
            sensors=container.sensors,
            start_year=start.year,
            end_year=end.year,
            run_id=run_id,
        )

        commits: list[PartitionCommitResult] = []
        total_rows = 0
        units = 0
        month_scopes = iter_month_windows(start, end)
        for sid in target_ids:
            sp_cutoffs: dict[str, date] = {}
            for family in SensorFamily:
                wm = container.checkpoint_store.get_watermark(family, sid)
                sp_cutoffs[family.value] = (
                    wm.sp_finalized_watermark
                    if wm is not None and wm.sp_finalized_watermark is not None
                    else date(1970, 1, 1)
                )
            for year, month, _ in month_scopes:
                container.gold_dimensions.build_partition_dimensions(sid, year, month, run_id)
                gold_res = container.gold_harmonization.build_partition(
                    shard_id=sid,
                    year=year,
                    month=month,
                    sp_cutoffs=sp_cutoffs,
                    effective_cutoff_date=cutoff,
                    run_id=run_id,
                )
                if gold_res.touched_owner_shards:
                    container.gold_harmonization.reconcile_event_owners(
                        gold_res.touched_owner_shards,
                        gold_res.affected_years or (year,),
                        run_id,
                    )
                part_key = f"shard_id={sid}/year={year}/month={month}"
                commits.append(
                    PartitionCommitResult("fact_fire_detections", part_key, gold_res.det_rows)
                )
                commits.append(
                    PartitionCommitResult(
                        "fact_grid_daily_fire_state", part_key, gold_res.grid_rows
                    )
                )
                total_rows += gold_res.det_rows + gold_res.grid_rows
                units += 1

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
        summary = await container.sp_backfill_reconciler.reconcile(
            ReconcileSPRequest(
                shard_ids=tuple(shard) if shard else (),
                lookback_days=lookback_days,
                as_of_date=parsed_as_of,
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
    data_dir: Annotated[
        Path | None, typer.Option("--data-dir", help="Override lakehouse root directory.")
    ] = None,
    config_dir: Annotated[
        Path | None, typer.Option("--config-dir", help="Override YAML configs directory.")
    ] = None,
) -> None:
    """Runs the complete Bronze -> Silver -> Gold Medallion pipeline end-to-end."""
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
        report = await container.pipeline_runner.run(
            RunPipelineRequest(
                start_date=start,
                end_date=end,
                shard_ids=tuple(shard) if shard else (),
                source_apis=apis,
                include_static=include_static,
                fail_fast=fail_fast or container.settings.fail_fast,
                effective_cutoff_date=cutoff,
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
            fn=_action,
        )
    )


@app.command("inspect-watermarks")
def inspect_watermarks(
    shard: Annotated[
        list[str] | None, typer.Option("--shard", help="Target shard_id filter.")
    ] = None,
    data_dir: Annotated[
        Path | None, typer.Option("--data-dir", help="Override lakehouse root directory.")
    ] = None,
    config_dir: Annotated[
        Path | None, typer.Option("--config-dir", help="Override YAML configs directory.")
    ] = None,
) -> None:
    """Inspects persisted SQLite WAL SP and NRT partition watermarks."""

    async def _action(container: PyroSyncContainer) -> int:
        known_ids = tuple(s.shard_id for s in container.shards)
        target_ids = tuple(shard) if shard else known_ids
        for sid in target_ids:
            if sid not in known_ids:
                raise ConfigurationError(f"Unknown shard_id requested: {sid!r}")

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


@app.command("sync-db")
def sync_db(
    layer: Annotated[
        str,
        typer.Option(
            "--layer", help="Medallion layer to sync: 'bronze', 'silver', 'gold', or 'all'."
        ),
    ] = "all",
    data_dir: Annotated[
        Path | None, typer.Option("--data-dir", help="Override lakehouse root directory.")
    ] = None,
    config_dir: Annotated[
        Path | None, typer.Option("--config-dir", help="Override YAML configs directory.")
    ] = None,
) -> None:
    """Synchronizes local Bronze, Silver, and Gold Parquet datasets to PostgreSQL."""
    target_layers = _resolve_sync_layers(layer)

    async def _action(container: PyroSyncContainer) -> int:
        if container.db_sink is None:
            raise ConfigurationError(
                "DATABASE_URL environment variable or .env setting is required for sync-db"
            )
        repos = {
            "bronze": container.bronze_repo,
            "silver": container.silver_repo,
            "gold": container.gold_repo,
        }
        table = Table(title="PyroSync PostgreSQL Sync Summary", box=box.SIMPLE)
        table.add_column("Layer")
        table.add_column("Dataset")
        table.add_column("Rows Synced", justify="right")

        for layer_name in target_layers:
            counts = sync_layer_from_repository(layer_name, repos[layer_name], container.db_sink)
            for ds_name, count in counts.items():
                table.add_row(layer_name, ds_name, str(count))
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


if __name__ == "__main__":
    app()
