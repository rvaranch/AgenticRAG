import pytest

from app.prompts.loader import PromptRegistry, get_default_registry


def test_default_registry_loads_all_agent_templates() -> None:
    registry = get_default_registry()

    for name in ["router", "follow_up_resolver", "grader", "query_rewriter", "generator", "validator"]:
        template = registry.get(name)
        assert template.version
        assert template.system_prompt.strip()
        assert template.user_prompt_template.strip()


def test_get_latest_returns_highest_version() -> None:
    registry = get_default_registry()
    template = registry.get("router", version="latest")
    assert template.name == "router"
    assert template.version == "1.0"


def test_get_specific_version() -> None:
    registry = get_default_registry()
    template = registry.get("router", version="1.0")
    assert template.version == "1.0"


def test_get_unknown_agent_raises_key_error() -> None:
    registry = get_default_registry()
    with pytest.raises(KeyError):
        registry.get("nonexistent_agent")


def test_get_unknown_version_raises_key_error() -> None:
    registry = get_default_registry()
    with pytest.raises(KeyError):
        registry.get("router", version="9.9")


def test_render_user_substitutes_variables() -> None:
    registry = get_default_registry()
    template = registry.get("grader")

    rendered = template.render_user(question="What is the leave policy?", passages="chunk_id: c1\ntext: 20 days")

    assert "What is the leave policy?" in rendered
    assert "chunk_id: c1" in rendered


def test_render_system_appends_examples() -> None:
    registry = get_default_registry()
    template = registry.get("grader")

    rendered = template.render_system()

    assert "grade retrieved document passages" in rendered
    assert "Few-shot examples" in rendered


def test_generator_template_omits_feedback_block_when_absent() -> None:
    registry = get_default_registry()
    template = registry.get("generator")

    rendered = template.render_user(
        history="(no prior turns)", question="q", passages="p", feedback=None
    )

    assert "Corrective note" not in rendered


def test_generator_template_includes_feedback_block_when_present() -> None:
    registry = get_default_registry()
    template = registry.get("generator")

    rendered = template.render_user(
        history="(no prior turns)", question="q", passages="p", feedback="fix the date claim"
    )

    assert "Corrective note from a failed fact-check: fix the date claim" in rendered


def test_registry_can_load_from_custom_directory(tmp_path) -> None:
    (tmp_path / "custom_agent.yaml").write_text(
        "version: \"2.3\"\n"
        "description: test\n"
        "system_prompt: |\n"
        "  You are a test agent.\n"
        "user_prompt_template: |\n"
        "  Question: {{ question }}\n",
        encoding="utf-8",
    )

    registry = PromptRegistry(templates_dir=tmp_path)
    template = registry.get("custom_agent")

    assert template.version == "2.3"
    assert template.render_user(question="hi") == "Question: hi"
