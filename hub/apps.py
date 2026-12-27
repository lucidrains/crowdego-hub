from __future__ import annotations

from django.apps import AppConfig


class HubConfig(AppConfig):
    default_auto_field = 'django.db.models.BigAutoField'
    name = 'hub'

    def ready(self) -> None:
        from hub.processors import register_builtin_processors

        register_builtin_processors()
