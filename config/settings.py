from __future__ import annotations

import os
from pathlib import Path

from django.core.exceptions import ImproperlyConfigured
from django.core.management.utils import get_random_secret_key

# paths & security

BASE_DIR = Path(__file__).resolve().parent.parent
DEBUG = os.environ.get('DJANGO_DEBUG', 'true').lower() == 'true'

SECRET_KEY = os.environ.get('DJANGO_SECRET_KEY', '')
if not SECRET_KEY:
    if not DEBUG:
        raise ImproperlyConfigured('Set DJANGO_SECRET_KEY when DEBUG is false.')
    SECRET_KEY = get_random_secret_key()

_raw_allowed_hosts = os.environ.get('DJANGO_ALLOWED_HOSTS', '').strip()
if _raw_allowed_hosts:
    ALLOWED_HOSTS = [h.strip() for h in _raw_allowed_hosts.split(',') if h.strip()]
elif DEBUG:
    ALLOWED_HOSTS = ['*']
else:
    ALLOWED_HOSTS = ['localhost', '127.0.0.1', '[::1]']

# apps & middleware

INSTALLED_APPS = [
    'django.contrib.staticfiles',
    'procrastinate.contrib.django',
    'hub.apps.HubConfig'
]

MIDDLEWARE = [
    'django.middleware.security.SecurityMiddleware',
    'django.middleware.common.CommonMiddleware',
    'django.middleware.csrf.CsrfViewMiddleware',
    'django.middleware.clickjacking.XFrameOptionsMiddleware'
]

ROOT_URLCONF = 'config.urls'
WSGI_APPLICATION = 'config.wsgi.application'
ASGI_APPLICATION = 'config.asgi.application'

TEMPLATES = [
    dict(
        BACKEND = 'django.template.backends.django.DjangoTemplates',
        DIRS = [BASE_DIR / 'templates'],
        APP_DIRS = True,
        OPTIONS = dict(
            context_processors = ['django.template.context_processors.request']
        )
    )
]

# database

DATABASES = dict(
    default = dict(
        ENGINE = 'django.db.backends.postgresql',
        NAME = os.environ.get('PGDATABASE', 'crowdego_hub'),
        USER = os.environ.get('PGUSER', 'crowdego'),
        PASSWORD = os.environ.get('PGPASSWORD', ''),
        HOST = os.environ.get('PGHOST', 'localhost'),
        PORT = os.environ.get('PGPORT', '5433')
    )
)

DEFAULT_AUTO_FIELD = 'django.db.models.BigAutoField'

# i18n, static & media

LANGUAGE_CODE = 'en-us'
TIME_ZONE = 'UTC'
USE_TZ = True

STATIC_URL = 'static/'
STATICFILES_DIRS = [BASE_DIR / 'static']
STATIC_ROOT = BASE_DIR / 'staticfiles'

MEDIA_URL = '/media/'
MEDIA_ROOT = Path(os.environ.get('CROWDEGO_MEDIA_ROOT', str(BASE_DIR / 'media')))
FILE_UPLOAD_MAX_MEMORY_SIZE = 10 * 1024 * 1024
DATA_UPLOAD_MAX_MEMORY_SIZE = 20 * 1024 * 1024

# procrastinate & crowdego pipeline

PROCRASTINATE_AUTODISCOVER_MODULE_NAME = 'tasks'

CROWDEGO_MAX_VIDEO_UPLOAD_BYTES = int(
    os.environ.get('CROWDEGO_MAX_VIDEO_UPLOAD_BYTES', str(500 * 1024 * 1024))
)
CROWDEGO_WILOR_CACHE_DIR = Path(
    os.environ.get(
        'CROWDEGO_WILOR_CACHE_DIR',
        str(Path.home() / '.cache' / 'supermimic' / 'wilor')
    )
)
CROWDEGO_WILOR_DEVICE = os.environ.get('CROWDEGO_WILOR_DEVICE', 'auto')
CROWDEGO_WILOR_BATCH_SIZE = int(os.environ.get('CROWDEGO_WILOR_BATCH_SIZE', '16'))
CROWDEGO_HAND_ASSETS_DIR = Path(
    os.environ.get(
        'CROWDEGO_HAND_ASSETS_DIR',
        str(Path.home() / '.cache' / 'supermimic' / 'hand_assets')
    )
)
CROWDEGO_POLICIES_DIR = Path(
    os.environ.get(
        'CROWDEGO_POLICIES_DIR',
        str(MEDIA_ROOT / 'policies')
    )
)
CROWDEGO_SUPERMIMIC_DEVICE = os.environ.get('CROWDEGO_SUPERMIMIC_DEVICE', 'auto')
