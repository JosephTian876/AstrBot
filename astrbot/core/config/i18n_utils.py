"""
配置元数据国际化工具

提供配置元数据的国际化键转换功能
"""

from typing import Any

from astrbot.core.desktop_runtime import is_desktop_managed_backend

# Fields added or given updated option labels/hints after the pinned v4.30.4
# Desktop WebUI bundle (D:\AstrBot\webui). Because AstrBot Desktop enforces an
# executable-pinned SHA-256 over runtime-manifest.json and webui/index.html,
# desktop-managed mode preserves literal descriptions/hints/labels from
# default.py for these keys so the stock v4.30.4 WebUI renders crisp text
# instead of raw i18n keys or truncated 2-item label arrays.
_DESKTOP_LITERAL_METADATA_KEYS: frozenset[str] = frozenset(
    {
        "ai_group.knowledgebase.kb_auto_timeout_seconds.description",
        "ai_group.knowledgebase.kb_auto_timeout_seconds.hint",
        "ai_group.others.agent.config.misc.tool_schema_mode.hint",
        "ai_group.others.agent.config.misc.tool_schema_mode.labels",
        "ai_group.others.provider_settings.unsupported_streaming_strategy.hint",
        "ai_group.others.provider_settings.unsupported_streaming_strategy.labels",
        "ai_group.others.provider_settings.image_compress_options.max_size.hint",
        "ai_group.others.provider_settings.model_image_max_bytes_kb.description",
        "ai_group.others.provider_settings.model_image_max_bytes_kb.hint",
        "access_group.whitelist.platform_settings.id_whitelist_log.hint",
        "system_group.system.backup_dir.description",
        "system_group.system.backup_dir.hint",
        "provider_group.provider.gm_explicit_cache_enabled.description",
        "provider_group.provider.gm_explicit_cache_enabled.hint",
        "provider_group.provider.gm_explicit_cache_enabled.labels",
        "provider_group.provider.gm_explicit_cache_ttl.description",
        "provider_group.provider.gm_explicit_cache_ttl.hint",
        "provider_group.provider.gm_explicit_cache_history_enabled.description",
        "provider_group.provider.gm_explicit_cache_history_enabled.hint",
        "provider_group.provider.gm_explicit_cache_history_step_tokens.description",
        "provider_group.provider.gm_explicit_cache_history_step_tokens.hint",
        "provider_group.provider.gm_native_tool_images.description",
        "provider_group.provider.gm_native_tool_images.hint",
        "provider_group.provider.gm_native_tool_images.labels",
        "provider_group.provider.gm_media_resolution.description",
        "provider_group.provider.gm_media_resolution.hint",
        "provider_group.provider.gm_media_resolution.labels",
        "provider_group.provider.enable_prompt_cache_key.description",
        "provider_group.provider.enable_prompt_cache_key.hint",
        "provider_group.provider.enable_prompt_cache_key.labels",
        "provider_group.provider.prompt_cache_retention.description",
        "provider_group.provider.prompt_cache_retention.hint",
        "provider_group.provider.prompt_cache_retention.labels",
        "provider_group.provider.anthropic_cache_ttl.description",
        "provider_group.provider.anthropic_cache_ttl.hint",
        "provider_group.provider.anthropic_cache_ttl.labels",
    }
)


class ConfigMetadataI18n:
    """配置元数据国际化转换器"""

    @staticmethod
    def _get_i18n_key(group: str, section: str, field: str, attr: str) -> str:
        """
        生成国际化键

        Args:
            group: 配置组，如 'ai_group', 'platform_group'
            section: 配置节，如 'agent_runner', 'general'
            field: 字段名，如 'enable', 'default_provider'
            attr: Metadata attribute, such as description, hint, labels, or subtitles.

        Returns:
            国际化键，格式如: 'ai_group.agent_runner.enable.description'
        """
        if field:
            return f"{group}.{section}.{field}.{attr}"
        else:
            return f"{group}.{section}.{attr}"

    @staticmethod
    def convert_to_i18n_keys(metadata: dict[str, Any]) -> dict[str, Any]:
        """
        将配置元数据转换为使用国际化键

        Args:
            metadata: 原始配置元数据字典

        Returns:
            使用国际化键的配置元数据字典
        """
        result = {}
        preserve_desktop_literals = is_desktop_managed_backend()

        def convert_items(
            group: str, section: str, items: dict[str, Any], prefix: str = ""
        ) -> dict[str, Any]:
            items_result: dict[str, Any] = {}

            for field_key, field_data in items.items():
                if not isinstance(field_data, dict):
                    items_result[field_key] = field_data
                    continue

                field_name = field_key
                field_path = f"{prefix}.{field_name}" if prefix else field_name

                field_result = {
                    key: value
                    for key, value in field_data.items()
                    if key not in {"description", "hint", "labels", "subtitles", "name"}
                }

                for attr in ("description", "hint", "labels", "subtitles", "name"):
                    if attr not in field_data:
                        continue
                    i18n_key = f"{group}.{section}.{field_path}.{attr}"
                    if (
                        preserve_desktop_literals
                        and i18n_key in _DESKTOP_LITERAL_METADATA_KEYS
                    ):
                        raw_value = field_data[attr]
                        field_result[attr] = (
                            list(raw_value)
                            if isinstance(raw_value, list)
                            else raw_value
                        )
                    else:
                        field_result[attr] = i18n_key

                if "items" in field_data and isinstance(field_data["items"], dict):
                    field_result["items"] = convert_items(
                        group, section, field_data["items"], field_path
                    )

                if "template_schema" in field_data and isinstance(
                    field_data["template_schema"], dict
                ):
                    field_result["template_schema"] = convert_items(
                        group,
                        section,
                        field_data["template_schema"],
                        f"{field_path}.template_schema",
                    )

                items_result[field_key] = field_result

            return items_result

        for group_key, group_data in metadata.items():
            group_result = {
                "name": f"{group_key}.name",
                "metadata": {},
            }

            for section_key, section_data in group_data.get("metadata", {}).items():
                section_result = {
                    key: value
                    for key, value in section_data.items()
                    if key not in {"description", "hint", "labels", "name"}
                }
                section_result["description"] = f"{group_key}.{section_key}.description"

                if "hint" in section_data:
                    section_result["hint"] = f"{group_key}.{section_key}.hint"

                if "items" in section_data and isinstance(section_data["items"], dict):
                    section_result["items"] = convert_items(
                        group_key, section_key, section_data["items"]
                    )

                group_result["metadata"][section_key] = section_result

            result[group_key] = group_result

        return result
