import contextvars
import logging
from pathlib import Path

import yaml
from jinja2 import Template
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

_TEMPLATES_DIR = Path(__file__).parent / "templates"

# Per-node record of which prompt template(s) fired during the current node's
# execution, so observability can attach it to that node's trace span. Same
# reset/read-after pattern as the LLM usage accumulator in app.core.llm_client.
_prompt_usage_log: contextvars.ContextVar[list | None] = contextvars.ContextVar(
    "prompt_usage_log", default=None
)


def reset_prompt_usage_log() -> None:
    _prompt_usage_log.set([])


def get_prompt_usage_log() -> list[dict]:
    log = _prompt_usage_log.get()
    return list(log) if log is not None else []


class PromptTemplate(BaseModel):
    name: str
    version: str
    description: str
    system_prompt: str
    user_prompt_template: str
    examples: list[dict] = Field(default_factory=list)

    def render_system(self, **context) -> str:
        text = Template(self.system_prompt).render(**context)
        if self.examples:
            text = f"{text}\n\n{self._render_examples()}"
        return text

    def render_user(self, **context) -> str:
        return Template(self.user_prompt_template).render(**context)

    def _render_examples(self) -> str:
        blocks = [
            f"Example input:\n{example.get('input', '')}\n"
            f"Example output:\n{example.get('output', '')}"
            for example in self.examples
        ]
        return "Few-shot examples:\n\n" + "\n\n".join(blocks)


def _version_key(version: str) -> tuple:
    return tuple(int(part) if part.isdigit() else part for part in version.split("."))


class PromptRegistry:
    """Loads YAML prompt templates from disk at construction time and serves them by name."""

    def __init__(self, templates_dir: Path | None = None) -> None:
        self._templates_dir = templates_dir or _TEMPLATES_DIR
        self._templates: dict[str, dict[str, PromptTemplate]] = {}
        self._load_all()

    def _load_all(self) -> None:
        for path in sorted(self._templates_dir.glob("*.yaml")):
            name = path.stem
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
            template = PromptTemplate(name=name, **data)
            self._templates.setdefault(name, {})[template.version] = template

        total = sum(len(versions) for versions in self._templates.values())
        logger.info("Loaded %d prompt template(s) from %s", total, self._templates_dir)

    def get(self, agent_name: str, version: str = "latest") -> PromptTemplate:
        versions = self._templates.get(agent_name)
        if not versions:
            raise KeyError(f"No prompt template registered for '{agent_name}'")

        if version == "latest":
            return versions[max(versions, key=_version_key)]

        if version not in versions:
            raise KeyError(f"No version '{version}' for prompt template '{agent_name}'")
        return versions[version]


_default_registry: PromptRegistry | None = None


def get_default_registry() -> PromptRegistry:
    global _default_registry
    if _default_registry is None:
        _default_registry = PromptRegistry()
    return _default_registry


def log_prompt_used(agent_name: str, template: PromptTemplate) -> None:
    logger.info(
        "prompt used: agent=%s version=%s",
        agent_name,
        template.version,
        extra={"prompt_agent": agent_name, "prompt_version": template.version},
    )
    log = _prompt_usage_log.get()
    if log is not None:
        log.append({"agent": agent_name, "version": template.version})
