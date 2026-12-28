from ..register import register_provider_adapter
from .openai_source import ProviderOpenAIOfficial


@register_provider_adapter(
    "xai_chat_completion", "xAI Chat Completion Provider Adapter"
)
class ProviderXAI(ProviderOpenAIOfficial):
    def __init__(
        self,
        provider_config: dict,
        provider_settings: dict,
    ) -> None:
        super().__init__(provider_config, provider_settings)

    def _apply_provider_specific_request_overrides(
        self, extra_body: dict, *args, **kwargs
    ):
        res = super()._apply_provider_specific_request_overrides(
            extra_body, *args, **kwargs
        )
        if bool(self.provider_config.get("xai_native_search", False)):
            extra_body.setdefault("search_parameters", {"mode": "auto"})
        return res
