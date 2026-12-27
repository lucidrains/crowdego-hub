from django.urls import path

from hub import views

urlpatterns = [
    path('', views.home, name = 'home'),
    path('greeting/', views.greeting, name = 'greeting'),
    path('videos/partial/', views.video_list_partial, name = 'video_list_partial'),
    path('videos/upload/', views.video_upload, name = 'video_upload'),
    path('videos/<uuid:video_id>/', views.video_detail, name = 'video_detail'),
    path(
        'videos/<uuid:video_id>/runs/',
        views.video_runs_partial,
        name = 'video_runs_partial'
    ),
    path(
        'videos/<uuid:video_id>/runs/enqueue/',
        views.enqueue_video_runs,
        name = 'enqueue_video_runs'
    ),
    path('hand-assets/', views.hand_assets_page, name = 'hand_assets'),
    path(
        'hand-assets/<slug:slug>/validate/',
        views.validate_hand_asset_view,
        name = 'validate_hand_asset'
    ),
    path('train/', views.training_hub, name = 'training_hub'),
    path(
        'train/<uuid:job_id>/',
        views.training_job_detail,
        name = 'training_job_detail'
    ),
    path(
        'train/<uuid:job_id>/partial/',
        views.training_job_partial,
        name = 'training_job_partial'
    ),
    path('api/processors/', views.api_processors, name = 'api_processors'),
    path('api/videos/', views.api_videos, name = 'api_videos'),
    path(
        'api/videos/<uuid:video_id>/',
        views.api_video_detail,
        name = 'api_video_detail'
    ),
    path(
        'api/videos/<uuid:video_id>/runs/',
        views.api_enqueue_runs,
        name = 'api_enqueue_runs'
    ),
    path('api/hand-assets/', views.api_hand_assets, name = 'api_hand_assets'),
    path(
        'api/hand-assets/<slug:slug>/',
        views.api_hand_asset_detail,
        name = 'api_hand_asset_detail'
    ),
    path(
        'api/hand-assets/<slug:slug>/validate/',
        views.api_hand_asset_validate,
        name = 'api_hand_asset_validate'
    ),
    path('api/trainings/', views.api_trainings, name = 'api_trainings'),
    path(
        'api/trainings/<uuid:job_id>/',
        views.api_training_detail,
        name = 'api_training_detail'
    ),
    path('media/<path:path>', views.serve_media, name = 'serve_media')
]
