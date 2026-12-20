"""Import the workbench service modules before any test patches a class.

Several modules bind ``TrainingRunService`` and its siblings by name when they are
first imported. When that first import happens inside a test that has patched
``training_runs.TrainingRunService`` (the ``training_page`` fixture does), the
patched class stays bound in those modules for the rest of the session, and later
tests fail with a fixture they never used. The suite's alphabetical order happened
to import them first; a different order exposed it. Importing them here, before any
test runs, makes the order irrelevant.
"""

import src.workbench.gguf_evaluation  # noqa: F401
import src.workbench.iteration_execution  # noqa: F401
import src.workbench.iterations  # noqa: F401
import src.workbench.training_plans  # noqa: F401
import src.workbench.training_recovery  # noqa: F401


# Historical validation records are deliberately not part of public checkouts.
# Keep their original tests available to maintainers who have the local records,
# while running the independent example/empty-state tests in every checkout.
def pytest_collection_modifyitems(items):
    from pathlib import Path

    import pytest

    root = Path(__file__).resolve().parents[2]
    # The original documentation assertions are retained locally, but several
    # assume README links to private files or a retired image. Public README
    # behavior is covered by test_public_checkout instead.
    obsolete_readme_tests = {
        "test_readme_points_to_authoritative_north_star",
        "test_readme_links_agent_setup_and_both_files_exist",
        "test_readme_quick_start_pins_dashboard_main_path",
        "test_quickstart_onboarding_docs_pinned",
        "test_english_quickstart_onboarding_parity_pinned",
        "test_quickstart_model_and_install_guidance_consistent",
        "test_hero_gif_is_real_recorded_asset",
    }
    optional_docs = {
        "AGENT_SETUP": root / "docs/agent-setup.md",
        "NORTH_STAR_FILE": root / "docs/plans/north-star.md",
        "TASK_SPEC_DESIGN": root / "docs/plans/task-spec-and-agent-adaptation-design.md",
        "USER_TRIAL_LOG": root / "docs/validation/user-trial-log.md",
    }
    optional = pytest.mark.skip(
        reason="optional local documentation is not included in this checkout"
    )
    obsolete = pytest.mark.skip(reason="superseded by public checkout README tests")
    for item in items:
        if item.path.name != "test_readme_alignment.py":
            continue
        name = item.originalname or item.name
        if name in obsolete_readme_tests:
            item.add_marker(obsolete)
        elif any(
            symbol in item.function.__code__.co_names and not path.is_file()
            for symbol, path in optional_docs.items()
        ):
            item.add_marker(optional)

    evidence = root / "docs/validation"
    required = (
        "complete-output-handoff-live-2026-10-22.json",
        "sft-answer-supervision-live-2026-10-22.json",
        "sft-answer-supervision-evidence-2026-10-22.tar.gz",
    )
    if all((evidence / name).is_file() for name in required):
        return
    archived_modules = {
        "test_archive_cards_ui.py",
        "test_archive_failure_counts_ui.py",
        "test_archive_selection_feedback_ui.py",
        "test_archive_numeric_resilience.py",
        "test_archive_resilience_data.py",
        "test_archive_resilience_ui.py",
        "test_case_comparison_evidence_ui.py",
        "test_case_comparison_ui.py",
        "test_delivery_archive_ui.py",
        "test_delivery_failed_evidence_ui.py",
        "test_delivery_optional_metadata_ui.py",
        "test_handoff_group_integrity_ui.py",
        "test_public_failure_contract.py",
        "test_showcase_data.py",
        "test_showcase_failed_output_ui.py",
        "test_study_archive_data.py",
        "test_study_archive_navigation_ui.py",
        "test_study_case_prompt_integrity.py",
        "test_study_missing_group_ui.py",
        "test_study_precision_resilience_ui.py",
    }
    independent = {
        "test_all_missing_sources_return_no_fake_entries_and_three_identified_errors",
        "test_missing_public_file_is_not_fabricated",
        "test_missing_delivery_file_does_not_expose_actual_server_path",
        "test_examples_reuse_exact_existing_sample_bytes_and_goals",
        "test_tolerant_examples_report_all_missing_without_writing",
        "test_cold_data_import_does_not_load_model_tracking_or_streamlit_libraries",
        "test_unknown_study_does_not_read_any_file",
    }
    historical_workspace_tests = {
        "test_public_history_is_reachable_without_writing_local_or_original_evidence",
        "test_other_historical_records_can_be_selected",
    }
    marker = pytest.mark.skip(reason="optional local historical records are not in this checkout")
    for item in items:
        name = item.originalname or item.name
        filename = item.path.name
        if (filename in archived_modules and name not in independent) or (
            filename == "test_showcase_workspace_ui.py" and name in historical_workspace_tests
        ):
            item.add_marker(marker)
