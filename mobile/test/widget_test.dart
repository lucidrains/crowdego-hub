import 'dart:convert';

import 'package:crowdego_hub/api_client.dart';
import 'package:crowdego_hub/main.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';

CrowdegoApiClient makeMockClient() {
  final mock = MockClient((request) async {
    if (request.url.path == '/api/hand-assets/') {
      return http.Response(
        jsonEncode({
          'hand_assets': [
            {'slug': 'ruka_v2', 'name': 'RUKA-v2 Hand', 'asset_format': 'urdf'},
          ],
        }),
        200,
      );
    }
    if (request.url.path == '/api/videos/' && request.method == 'GET') {
      return http.Response(jsonEncode({'videos': []}), 200);
    }
    if (request.url.path == '/api/videos/' && request.method == 'POST') {
      return http.Response(
        jsonEncode({
          'id': 'vid-1',
          'title': 'Pinch Take 1',
          'task_label': 'pinch-cube',
          'original_filename': 'clip.mp4',
          'runs': [
            {
              'id': 'r1',
              'processor': 'hand_detect',
              'kind': 'neural',
              'status': 'succeeded',
              'summary': {'has_hands': true},
              'artifact_urls': {},
              'error': '',
            },
            {
              'id': 'r2',
              'processor': 'wilor_hands',
              'kind': 'neural',
              'status': 'succeeded',
              'summary': {'hands_detected': 'right'},
              'artifact_urls': {},
              'error': '',
            },
            {
              'id': 'r3',
              'processor': 'supermimic_policy',
              'kind': 'neural',
              'status': 'succeeded',
              'summary': {'track_return': '0.50 -> 0.91'},
              'artifact_urls': {'policy_pt': '/media/policies/r3/ruka.pt'},
              'error': '',
            },
            {
              'id': 'r4',
              'processor': 'vla_policy',
              'kind': 'neural',
              'status': 'succeeded',
              'summary': {'vla_track_return': '0.91 (RL) -> 0.88 (VLA)'},
              'artifact_urls': {'vla_policy_pt': '/media/policies/r4/vla.pt'},
              'error': '',
            },
          ],
        }),
        201,
      );
    }
    return http.Response('{}', 200);
  });
  return CrowdegoApiClient(
    baseUrl: 'http://127.0.0.1:8000',
    client: mock,
    multipartFileBuilder: (field, path) async =>
        http.MultipartFile.fromBytes(field, [0, 1], filename: 'clip.mp4'),
  );
}

void main() {
  testWidgets('captures video and runs full RL -> VLA pipeline flow', (
    tester,
  ) async {
    await tester.pumpWidget(
      CrowdegoApp(
        apiClient: makeMockClient(),
        onPickVideo: (_) async => '/tmp/clip.mp4',
      ),
    );
    await tester.pumpAndSettle();

    expect(find.text('Full Pipeline (WiLoR → RL → PiZero VLA)'), findsOneWidget);

    await tester.tap(find.text('Record Video'));
    await tester.pumpAndSettle();
    expect(find.text('clip.mp4'), findsOneWidget);

    final uploadBtn = find.text('Upload & Run RL → VLA');
    await tester.ensureVisible(uploadBtn);
    await tester.pumpAndSettle();
    await tester.tap(uploadBtn);
    await tester.pumpAndSettle();

    expect(find.text('1. Hand & Ego Screen'), findsOneWidget);
    expect(find.text('3. SuperMimic RL Sim'), findsOneWidget);
    expect(find.text('4. PiZero VLA Trainer'), findsOneWidget);
    expect(find.text('PiZero VLA Checkpoint Ready'), findsOneWidget);
  });

  testWidgets('fits a small screen with enlarged text', (tester) async {
    tester.view.physicalSize = const Size(320, 568);
    tester.view.devicePixelRatio = 1;
    tester.platformDispatcher.textScaleFactorTestValue = 2;
    addTearDown(tester.view.resetPhysicalSize);
    addTearDown(tester.view.resetDevicePixelRatio);
    addTearDown(tester.platformDispatcher.clearTextScaleFactorTestValue);

    await tester.pumpWidget(CrowdegoApp(apiClient: makeMockClient()));
    await tester.pumpAndSettle();

    expect(tester.takeException(), isNull);
  });
}
