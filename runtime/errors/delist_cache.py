from __future__ import annotations

import redis

_DELIST_STATUSES = (404, 410)


class DelistCache:
    def __init__(self, redis_url: str) -> None:
        self._redis_url = redis_url

    def _client(self) -> redis.Redis:
        return redis.Redis.from_url(self._redis_url, socket_connect_timeout=1, socket_timeout=1)

    @staticmethod
    def _key(model: str, provider: str) -> str:
        return f"aiih:delist:{model}:{provider}"

    def remember(self, model: str, provider: str, ttl_s: int = 900) -> None:
        try:
            self._client().setex(self._key(model, provider), ttl_s, "1")
        except redis.RedisError:
            pass

    def is_delisted(self, model: str, provider: str) -> bool:
        try:
            return bool(self._client().exists(self._key(model, provider)))
        except redis.RedisError:
            return False


def should_remember_delist(*, model_in_tags: bool, upstream_status: int) -> bool:
    return not model_in_tags and upstream_status in _DELIST_STATUSES

_cache: DelistCache | None = None


def delist_cache() -> DelistCache:
    global _cache
    if _cache is None:
        from config.settings import settings

        _cache = DelistCache(settings.redis_url)
    return _cache
