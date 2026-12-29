import 'dart:convert';
import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:http/http.dart' as http;

const _activeStatuses = {'waiting', 'queued', 'running'};

String defaultServerUrl() {
  if (!kIsWeb && Platform.isAndroid) {
    return 'http://10.0.2.2:8000';
  }
  return 'http://127.0.0.1:8000';
}

class HandAssetOption {
  const HandAssetOption({
    required this.slug,
    required this.name,
    required this.format,
  });

  final String slug;
  final String name;
  final String format;

  factory HandAssetOption.fromJson(Map<String, dynamic> json) {
    return HandAssetOption(
      slug: (json['slug'] ?? '').toString(),
      name: (json['name'] ?? json['slug'] ?? '').toString(),
      format: (json['asset_format'] ?? '').toString(),
    );
  }
}

class RunItem {
  const RunItem({
    required this.id,
    required this.processor,
    required this.kind,
    required this.status,
    required this.summary,
    required this.artifactUrls,
    required this.error,
    required this.elapsedSeconds,
  });

  final String id;
  final String processor;
  final String kind;
  final String status;
  final Map<String, dynamic> summary;
  final Map<String, String> artifactUrls;
  final String error;
  final double? elapsedSeconds;

  bool get isActive => _activeStatuses.contains(status);

  factory RunItem.fromJson(Map<String, dynamic> json) {
    final rawArtifacts = json['artifact_urls'];
    final artifacts = <String, String>{};
    if (rawArtifacts is Map) {
      for (final entry in rawArtifacts.entries) {
        artifacts[entry.key.toString()] = entry.value.toString();
      }
    }
    return RunItem(
      id: (json['id'] ?? '').toString(),
      processor: (json['processor'] ?? '').toString(),
      kind: (json['kind'] ?? '').toString(),
      status: (json['status'] ?? 'queued').toString(),
      summary: json['summary'] is Map<String, dynamic>
          ? Map<String, dynamic>.from(json['summary'] as Map<String, dynamic>)
          : const {},
      artifactUrls: artifacts,
      error: (json['error'] ?? '').toString(),
      elapsedSeconds: (json['elapsed_seconds'] as num?)?.toDouble(),
    );
  }
}

class VideoItem {
  const VideoItem({
    required this.id,
    required this.title,
    required this.taskLabel,
    required this.filename,
    required this.hasHands,
    required this.isEgocentric,
    required this.durationSeconds,
    required this.runs,
  });

  final String id;
  final String title;
  final String taskLabel;
  final String filename;
  final bool? hasHands;
  final bool? isEgocentric;
  final double? durationSeconds;
  final List<RunItem> runs;

  bool get hasActiveRuns => runs.any((r) => r.isActive);

  RunItem? latestRun(String processor) {
    for (final run in runs.reversed) {
      if (run.processor == processor) {
        return run;
      }
    }
    return null;
  }

  bool get wilorReady => latestRun('wilor_hands')?.status == 'succeeded';
  bool get rlReady => latestRun('supermimic_policy')?.status == 'succeeded';
  bool get vlaReady => latestRun('vla_policy')?.status == 'succeeded';

  String? get rlCheckpointUrl =>
      latestRun('supermimic_policy')?.artifactUrls['policy_pt'];
  String? get vlaCheckpointUrl =>
      latestRun('vla_policy')?.artifactUrls['vla_policy_pt'];

  factory VideoItem.fromJson(Map<String, dynamic> json) {
    final rawRuns = json['runs'];
    final parsedRuns = rawRuns is List
        ? rawRuns
            .whereType<Map>()
            .map((r) => RunItem.fromJson(Map<String, dynamic>.from(r)))
            .toList()
        : const <RunItem>[];
    return VideoItem(
      id: (json['id'] ?? '').toString(),
      title: (json['title'] ?? 'Untitled clip').toString(),
      taskLabel: (json['task_label'] ?? '').toString(),
      filename: (json['original_filename'] ?? '').toString(),
      hasHands: json['has_hands'] as bool?,
      isEgocentric: json['is_egocentric'] as bool?,
      durationSeconds: (json['duration_seconds'] as num?)?.toDouble(),
      runs: parsedRuns,
    );
  }
}

class TrainingJobItem {
  const TrainingJobItem({
    required this.id,
    required this.name,
    required this.handAsset,
    required this.status,
    required this.checkpointUrl,
    required this.vlaCheckpointUrl,
    required this.summary,
    required this.error,
    required this.elapsedSeconds,
  });

  final String id;
  final String name;
  final String handAsset;
  final String status;
  final String? checkpointUrl;
  final String? vlaCheckpointUrl;
  final Map<String, dynamic> summary;
  final String error;
  final double? elapsedSeconds;

  bool get isActive => _activeStatuses.contains(status);

  factory TrainingJobItem.fromJson(Map<String, dynamic> json) {
    return TrainingJobItem(
      id: (json['id'] ?? '').toString(),
      name: (json['name'] ?? 'Policy job').toString(),
      handAsset: (json['hand_asset'] ?? '').toString(),
      status: (json['status'] ?? 'queued').toString(),
      checkpointUrl: json['checkpoint_url']?.toString(),
      vlaCheckpointUrl: json['vla_checkpoint_url']?.toString(),
      summary: json['summary'] is Map<String, dynamic>
          ? Map<String, dynamic>.from(json['summary'] as Map<String, dynamic>)
          : const {},
      error: (json['error'] ?? '').toString(),
      elapsedSeconds: (json['elapsed_seconds'] as num?)?.toDouble(),
    );
  }
}

class CrowdegoApiClient {
  CrowdegoApiClient({
    String? baseUrl,
    http.Client? client,
    Future<http.MultipartFile> Function(String field, String path)?
        multipartFileBuilder,
  })  : baseUrl = _normalizeBaseUrl(baseUrl ?? defaultServerUrl()),
        _client = client ?? http.Client(),
        _multipartFileBuilder =
            multipartFileBuilder ?? http.MultipartFile.fromPath;

  String baseUrl;
  final http.Client _client;
  final Future<http.MultipartFile> Function(String field, String path)
      _multipartFileBuilder;

  static String _normalizeBaseUrl(String raw) {
    final trimmed = raw.trim();
    if (trimmed.isEmpty) {
      return defaultServerUrl();
    }
    return trimmed.endsWith('/')
        ? trimmed.substring(0, trimmed.length - 1)
        : trimmed;
  }

  void setBaseUrl(String raw) {
    baseUrl = _normalizeBaseUrl(raw);
  }

  Uri _uri(String path) => Uri.parse('$baseUrl$path');

  Map<String, dynamic> _decodeObject(http.Response resp) {
    final body = resp.body.isEmpty ? <String, dynamic>{} : jsonDecode(resp.body);
    final map = body is Map<String, dynamic> ? body : <String, dynamic>{};
    if (resp.statusCode >= 400) {
      final msg = map['error']?.toString() ?? 'HTTP ${resp.statusCode}';
      throw Exception(msg);
    }
    return map;
  }

  Future<List<HandAssetOption>> fetchHandAssets() async {
    final resp = await _client.get(_uri('/api/hand-assets/'));
    final data = _decodeObject(resp);
    final items = data['hand_assets'];
    if (items is! List) return const [];
    return items
        .whereType<Map>()
        .map((e) => HandAssetOption.fromJson(Map<String, dynamic>.from(e)))
        .toList();
  }

  Future<List<VideoItem>> fetchVideos() async {
    final resp = await _client.get(_uri('/api/videos/'));
    final data = _decodeObject(resp);
    final items = data['videos'];
    if (items is! List) return const [];
    return items
        .whereType<Map>()
        .map((e) => VideoItem.fromJson(Map<String, dynamic>.from(e)))
        .toList();
  }

  Future<VideoItem> fetchVideo(String videoId) async {
    final resp = await _client.get(_uri('/api/videos/$videoId/'));
    return VideoItem.fromJson(_decodeObject(resp));
  }

  Future<VideoItem> uploadVideo({
    required String filePath,
    String title = '',
    String taskLabel = '',
    String handAsset = 'ruka_v2',
    bool runFullPipeline = true,
  }) async {
    final request = http.MultipartRequest('POST', _uri('/api/videos/'));
    request.fields['title'] = title;
    request.fields['task_label'] = taskLabel;
    if (runFullPipeline) {
      request.fields['preset'] = 'full';
      request.fields['hand_asset'] = handAsset;
    }
    request.files.add(await _multipartFileBuilder('file', filePath));

    final streamed = await _client.send(request);
    final resp = await http.Response.fromStream(streamed);
    return VideoItem.fromJson(_decodeObject(resp));
  }

  Future<void> enqueueVlaPipeline(
    String videoId, {
    String handAsset = 'ruka_v2',
  }) async {
    final resp = await _client.post(
      _uri('/api/videos/$videoId/runs/'),
      headers: const {'Content-Type': 'application/json'},
      body: jsonEncode({
        'processors': ['vla_policy'],
        'reuse_succeeded': true,
        'params': {
          'supermimic_policy': {'hand_asset': handAsset},
        },
      }),
    );
    _decodeObject(resp);
  }

  Future<TrainingJobItem> enqueueTrainingJob({
    required List<String> videoIds,
    required String handAsset,
    String name = '',
    bool trainVla = true,
  }) async {
    final resp = await _client.post(
      _uri('/api/trainings/'),
      headers: const {'Content-Type': 'application/json'},
      body: jsonEncode({
        'name': name,
        'hand_asset': handAsset,
        'video_ids': videoIds,
        'params': {'train_vla': trainVla},
      }),
    );
    return TrainingJobItem.fromJson(_decodeObject(resp));
  }

  Future<TrainingJobItem> fetchTrainingJob(String jobId) async {
    final resp = await _client.get(_uri('/api/trainings/$jobId/'));
    return TrainingJobItem.fromJson(_decodeObject(resp));
  }
}
