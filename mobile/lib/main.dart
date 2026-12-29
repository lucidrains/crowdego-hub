import 'dart:async';
import 'dart:io';

import 'package:crowdego_hub/api_client.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:image_picker/image_picker.dart';

typedef VideoPickCallback = Future<String?> Function(ImageSource source);

abstract final class _Palette {
  static const bg = Color(0xFF09090B);
  static const surface = Color(0xFF111115);
  static const elevated = Color(0xFF18181D);
  static const borderSubtle = Color(0x14FFFFFF);
  static const borderDefault = Color(0x1FFFFFFF);

  static const brand = Color(0xFF42B883);
  static const brandBright = Color(0xFF4ADE80);
  static const brandInk = Color(0xFF05160E);
  static const indigo = Color(0xFF747BFF);
  static const indigoBright = Color(0xFF9499FF);
  static const amber = Color(0xFFF59E0B);
  static const rose = Color(0xFFFB7185);

  static const text1 = Color(0xFFF4F4F5);
  static const text2 = Color(0xFFA1A1AA);
  static const text3 = Color(0xFF71717A);
}

void main() {
  runApp(const CrowdegoApp());
}

class CrowdegoApp extends StatelessWidget {
  const CrowdegoApp({super.key, this.apiClient, this.onPickVideo});

  final CrowdegoApiClient? apiClient;
  final VideoPickCallback? onPickVideo;

  @override
  Widget build(BuildContext context) {
    final baseScheme = ColorScheme.fromSeed(
      seedColor: _Palette.brand,
      brightness: Brightness.dark,
    ).copyWith(
      primary: _Palette.brand,
      onPrimary: _Palette.brandInk,
      secondary: _Palette.indigo,
      surface: _Palette.surface,
      error: _Palette.rose,
    );

    return MaterialApp(
      title: 'Crowdego Hub',
      theme: ThemeData(
        useMaterial3: true,
        brightness: Brightness.dark,
        colorScheme: baseScheme,
        scaffoldBackgroundColor: _Palette.bg,
        appBarTheme: const AppBarTheme(
          backgroundColor: _Palette.bg,
          surfaceTintColor: Colors.transparent,
          elevation: 0,
          scrolledUnderElevation: 0,
          foregroundColor: _Palette.text1,
        ),
        inputDecorationTheme: InputDecorationTheme(
          filled: true,
          fillColor: _Palette.bg,
          isDense: true,
          contentPadding:
              const EdgeInsets.symmetric(horizontal: 12, vertical: 11),
          labelStyle: const TextStyle(color: _Palette.text2, fontSize: 13),
          hintStyle: const TextStyle(color: _Palette.text3, fontSize: 13),
          border: OutlineInputBorder(
            borderRadius: BorderRadius.circular(10),
            borderSide: const BorderSide(color: _Palette.borderDefault),
          ),
          enabledBorder: OutlineInputBorder(
            borderRadius: BorderRadius.circular(10),
            borderSide: const BorderSide(color: _Palette.borderDefault),
          ),
          focusedBorder: OutlineInputBorder(
            borderRadius: BorderRadius.circular(10),
            borderSide: const BorderSide(color: _Palette.brand, width: 1.4),
          ),
        ),
        filledButtonTheme: FilledButtonThemeData(
          style: FilledButton.styleFrom(
            backgroundColor: _Palette.brand,
            foregroundColor: _Palette.brandInk,
            disabledBackgroundColor: _Palette.elevated,
            disabledForegroundColor: _Palette.text3,
            textStyle: Typography.material2021().white.labelLarge?.copyWith(
                  fontWeight: FontWeight.w700,
                  fontSize: 14,
                  letterSpacing: -0.2,
                ),
            padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 13),
            shape: RoundedRectangleBorder(
              borderRadius: BorderRadius.circular(10),
            ),
          ),
        ),
        outlinedButtonTheme: OutlinedButtonThemeData(
          style: OutlinedButton.styleFrom(
            foregroundColor: _Palette.text1,
            backgroundColor: _Palette.elevated,
            side: const BorderSide(color: _Palette.borderDefault),
            textStyle: Typography.material2021().white.labelLarge?.copyWith(
                  fontWeight: FontWeight.w600,
                  fontSize: 14,
                ),
            padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 13),
            shape: RoundedRectangleBorder(
              borderRadius: BorderRadius.circular(10),
            ),
          ),
        ),
        navigationBarTheme: NavigationBarThemeData(
          backgroundColor: const Color(0xFF0D0D11),
          indicatorColor: _Palette.brand.withValues(alpha: 0.16),
          labelTextStyle: WidgetStateProperty.resolveWith(
            (states) => TextStyle(
              fontSize: 12,
              fontWeight: states.contains(WidgetState.selected)
                  ? FontWeight.w600
                  : FontWeight.w500,
              color: states.contains(WidgetState.selected)
                  ? _Palette.text1
                  : _Palette.text3,
            ),
          ),
          iconTheme: WidgetStateProperty.resolveWith(
            (states) => IconThemeData(
              size: 21,
              color: states.contains(WidgetState.selected)
                  ? _Palette.brandBright
                  : _Palette.text3,
            ),
          ),
        ),
      ),
      home: CrowdegoHome(
        apiClient: apiClient ?? CrowdegoApiClient(),
        onPickVideo: onPickVideo,
      ),
    );
  }
}

class CrowdegoHome extends StatefulWidget {
  const CrowdegoHome({
    super.key,
    required this.apiClient,
    this.onPickVideo,
  });

  final CrowdegoApiClient apiClient;
  final VideoPickCallback? onPickVideo;

  @override
  State<CrowdegoHome> createState() => _CrowdegoHomeState();
}

class _CrowdegoHomeState extends State<CrowdegoHome> {
  final _picker = ImagePicker();
  late final TextEditingController _serverCtrl;
  final _titleCtrl = TextEditingController();
  final _taskCtrl = TextEditingController();

  int _tabIndex = 0;
  String? _selectedPath;
  bool _runFullPipeline = true;
  bool _uploading = false;
  bool _connecting = false;
  bool _connected = false;
  String? _statusMessage;

  List<HandAssetOption> _handAssets = const [
    HandAssetOption(slug: 'ruka_v2', name: 'RUKA-v2 Hand', format: 'urdf'),
    HandAssetOption(slug: 'wuji_right', name: 'Wuji Right Hand', format: 'mjcf'),
  ];
  String _selectedHandAsset = 'ruka_v2';

  List<VideoItem> _videos = const [];
  final Set<String> _selectedVideoIds = <String>{};

  @override
  void initState() {
    super.initState();
    _serverCtrl = TextEditingController(text: widget.apiClient.baseUrl);
    unawaited(_refreshServer());
  }

  @override
  void dispose() {
    _serverCtrl.dispose();
    _titleCtrl.dispose();
    _taskCtrl.dispose();
    super.dispose();
  }

  String get _serverHostLabel {
    final uri = Uri.tryParse(widget.apiClient.baseUrl);
    if (uri == null || uri.host.isEmpty) return widget.apiClient.baseUrl;
    return uri.hasPort ? '${uri.host}:${uri.port}' : uri.host;
  }

  Future<void> _refreshServer() async {
    widget.apiClient.setBaseUrl(_serverCtrl.text);
    setState(() {
      _connecting = true;
      _statusMessage = null;
    });
    try {
      final results = await Future.wait<dynamic>([
        widget.apiClient.fetchHandAssets(),
        widget.apiClient.fetchVideos(),
      ]);
      if (!mounted) return;
      final assets = results[0] as List<HandAssetOption>;
      final videos = results[1] as List<VideoItem>;
      setState(() {
        _connected = true;
        _connecting = false;
        if (assets.isNotEmpty) {
          _handAssets = assets;
          if (!assets.any((a) => a.slug == _selectedHandAsset)) {
            _selectedHandAsset = assets.first.slug;
          }
        }
        _videos = videos;
      });
    } catch (err) {
      if (!mounted) return;
      setState(() {
        _connected = false;
        _connecting = false;
        _statusMessage = 'Server offline (${widget.apiClient.baseUrl}): $err';
      });
    }
  }

  Future<void> _openServerSheet() async {
    await showModalBottomSheet<void>(
      context: context,
      isScrollControlled: true,
      backgroundColor: _Palette.surface,
      shape: const RoundedRectangleBorder(
        borderRadius: BorderRadius.vertical(top: Radius.circular(18)),
        side: BorderSide(color: _Palette.borderDefault),
      ),
      builder: (sheetCtx) {
        return Padding(
          padding: EdgeInsets.fromLTRB(
            18,
            18,
            18,
            MediaQuery.of(sheetCtx).viewInsets.bottom + 24,
          ),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              const Text(
                'Hub Server Connection',
                style: TextStyle(
                  fontSize: 16,
                  fontWeight: FontWeight.w700,
                  color: _Palette.text1,
                ),
              ),
              const SizedBox(height: 6),
              const Text(
                'Point to your Django Crowdego Hub instance on LAN or localhost.',
                style: TextStyle(fontSize: 13, color: _Palette.text2),
              ),
              const SizedBox(height: 14),
              TextField(
                controller: _serverCtrl,
                decoration: const InputDecoration(
                  labelText: 'Server URL',
                  hintText: 'http://<mac-ip>:8000',
                ),
                onSubmitted: (_) {
                  Navigator.of(sheetCtx).pop();
                  unawaited(_refreshServer());
                },
              ),
              const SizedBox(height: 14),
              FilledButton.icon(
                onPressed: () {
                  Navigator.of(sheetCtx).pop();
                  unawaited(_refreshServer());
                },
                icon: const Icon(Icons.sync, size: 18),
                label: const Text('Connect & Sync'),
              ),
            ],
          ),
        );
      },
    );
  }

  Future<void> _pickVideo(ImageSource source) async {
    try {
      final String? path;
      if (widget.onPickVideo != null) {
        path = await widget.onPickVideo!(source);
      } else {
        final file = await _picker.pickVideo(source: source);
        path = file?.path;
      }
      if (!mounted || path == null || path.isEmpty) return;
      setState(() {
        _selectedPath = path;
        _statusMessage = null;
      });
    } catch (err) {
      if (!mounted) return;
      setState(() => _statusMessage = 'Video capture failed: $err');
    }
  }

  Future<void> _uploadSelected() async {
    final path = _selectedPath;
    if (path == null || path.isEmpty) {
      setState(() => _statusMessage = 'Record or pick a video first.');
      return;
    }
    widget.apiClient.setBaseUrl(_serverCtrl.text);
    setState(() {
      _uploading = true;
      _statusMessage = null;
    });
    try {
      final created = await widget.apiClient.uploadVideo(
        filePath: path,
        title: _titleCtrl.text.trim(),
        taskLabel: _taskCtrl.text.trim(),
        handAsset: _selectedHandAsset,
        runFullPipeline: _runFullPipeline,
      );
      if (!mounted) return;
      setState(() {
        _uploading = false;
        _selectedPath = null;
        _titleCtrl.clear();
        _videos = [created, ..._videos.where((v) => v.id != created.id)];
      });
      await Navigator.of(context).push(
        MaterialPageRoute<void>(
          builder: (_) => VideoPipelineScreen(
            apiClient: widget.apiClient,
            initialVideo: created,
            defaultHandAsset: _selectedHandAsset,
          ),
        ),
      );
      unawaited(_refreshServer());
    } catch (err) {
      if (!mounted) return;
      setState(() {
        _uploading = false;
        _statusMessage = 'Upload failed: $err';
      });
    }
  }

  Future<void> _launchMultiVideoTraining() async {
    if (_selectedVideoIds.isEmpty) return;
    widget.apiClient.setBaseUrl(_serverCtrl.text);
    try {
      final job = await widget.apiClient.enqueueTrainingJob(
        videoIds: _selectedVideoIds.toList(),
        handAsset: _selectedHandAsset,
        name: '$_selectedHandAsset (${_selectedVideoIds.length} clips)',
        trainVla: true,
      );
      if (!mounted) return;
      setState(() => _selectedVideoIds.clear());
      await Navigator.of(context).push(
        MaterialPageRoute<void>(
          builder: (_) => TrainingJobScreen(
            apiClient: widget.apiClient,
            initialJob: job,
          ),
        ),
      );
    } catch (err) {
      if (!mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text('Training failed: $err')),
      );
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        titleSpacing: 16,
        title: Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            Container(
              width: 26,
              height: 26,
              decoration: BoxDecoration(
                borderRadius: BorderRadius.circular(7),
                gradient: LinearGradient(
                  colors: [
                    _Palette.brand.withValues(alpha: 0.25),
                    _Palette.indigo.withValues(alpha: 0.28),
                  ],
                ),
                border: Border.all(color: _Palette.borderDefault),
              ),
              child: const Icon(
                Icons.pan_tool_outlined,
                size: 14,
                color: _Palette.brandBright,
              ),
            ),
            const SizedBox(width: 9),
            const Flexible(
              child: Text.rich(
                TextSpan(
                  text: 'crowdego',
                  style: TextStyle(
                    fontSize: 16,
                    fontWeight: FontWeight.w700,
                    letterSpacing: -0.4,
                    color: _Palette.text1,
                  ),
                  children: [
                    TextSpan(
                      text: '·hub',
                      style: TextStyle(color: _Palette.brand),
                    ),
                  ],
                ),
                overflow: TextOverflow.ellipsis,
                maxLines: 1,
              ),
            ),
          ],
        ),
        actions: [
          Padding(
            padding: const EdgeInsets.only(right: 12),
            child: InkWell(
              borderRadius: BorderRadius.circular(999),
              onTap: _openServerSheet,
              child: Container(
                padding:
                    const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
                decoration: BoxDecoration(
                  color: _Palette.surface,
                  borderRadius: BorderRadius.circular(999),
                  border: Border.all(
                    color: _connected
                        ? _Palette.brand.withValues(alpha: 0.35)
                        : _Palette.borderDefault,
                  ),
                ),
                child: Row(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    if (_connecting)
                      const SizedBox(
                        width: 9,
                        height: 9,
                        child: CircularProgressIndicator(
                          strokeWidth: 1.5,
                          color: _Palette.brand,
                        ),
                      )
                    else
                      Container(
                        width: 7,
                        height: 7,
                        decoration: BoxDecoration(
                          shape: BoxShape.circle,
                          color: _connected ? _Palette.brand : _Palette.text3,
                        ),
                      ),
                    const SizedBox(width: 6),
                    ConstrainedBox(
                      constraints: const BoxConstraints(maxWidth: 124),
                      child: Text(
                        _connected ? _serverHostLabel : 'Offline',
                        overflow: TextOverflow.ellipsis,
                        style: const TextStyle(
                          fontSize: 11.5,
                          fontWeight: FontWeight.w600,
                          color: _Palette.text2,
                        ),
                      ),
                    ),
                  ],
                ),
              ),
            ),
          ),
        ],
        bottom: const PreferredSize(
          preferredSize: Size.fromHeight(1),
          child: Divider(height: 1, thickness: 1, color: _Palette.borderSubtle),
        ),
      ),
      body: _tabIndex == 0 ? _buildCaptureTab() : _buildDemosTab(),
      bottomNavigationBar: Container(
        decoration: const BoxDecoration(
          border: Border(top: BorderSide(color: _Palette.borderSubtle)),
        ),
        child: NavigationBar(
          height: 64,
          selectedIndex: _tabIndex,
          onDestinationSelected: (idx) {
            setState(() => _tabIndex = idx);
            if (idx == 1) unawaited(_refreshServer());
          },
          destinations: const [
            NavigationDestination(
              icon: Icon(Icons.videocam_outlined),
              selectedIcon: Icon(Icons.videocam),
              label: 'Capture',
            ),
            NavigationDestination(
              icon: Icon(Icons.video_library_outlined),
              selectedIcon: Icon(Icons.video_library),
              label: 'Demos & Train',
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildCaptureTab() {
    final filename = _selectedPath?.split(Platform.pathSeparator).last;

    return ListView(
      padding: const EdgeInsets.fromLTRB(16, 16, 16, 24),
      children: [
        // Hero capture card
        _SurfaceCard(
          highlighted: filename != null,
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              Row(
                children: [
                  Container(
                    width: 34,
                    height: 34,
                    decoration: BoxDecoration(
                      color: filename != null
                          ? _Palette.brand.withValues(alpha: 0.16)
                          : _Palette.elevated,
                      borderRadius: BorderRadius.circular(9),
                      border: Border.all(
                        color: filename != null
                            ? _Palette.brand.withValues(alpha: 0.45)
                            : _Palette.borderDefault,
                      ),
                    ),
                    child: Icon(
                      filename != null
                          ? Icons.movie_outlined
                          : Icons.videocam_outlined,
                      size: 18,
                      color: filename != null
                          ? _Palette.brandBright
                          : _Palette.text2,
                    ),
                  ),
                  const SizedBox(width: 11),
                  Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text(
                          filename ?? 'Egocentric Capture',
                          overflow: TextOverflow.ellipsis,
                          style: const TextStyle(
                            fontSize: 15,
                            fontWeight: FontWeight.w700,
                            letterSpacing: -0.2,
                            color: _Palette.text1,
                          ),
                        ),
                        const SizedBox(height: 1),
                        Text(
                          filename != null
                              ? 'Clip staged · ready to enqueue'
                              : 'Record or pick a clip for RL → PiZero VLA',
                          style: const TextStyle(
                            fontSize: 12,
                            color: _Palette.text2,
                          ),
                        ),
                      ],
                    ),
                  ),
                  if (filename != null)
                    IconButton(
                      visualDensity: VisualDensity.compact,
                      tooltip: 'Clear video',
                      onPressed: _uploading
                          ? null
                          : () => setState(() => _selectedPath = null),
                      icon: const Icon(
                        Icons.close,
                        size: 18,
                        color: _Palette.text2,
                      ),
                    ),
                ],
              ),
              const SizedBox(height: 14),
              LayoutBuilder(
                builder: (context, constraints) {
                  final textScale = MediaQuery.textScalerOf(context).scale(1);
                  final compact = constraints.maxWidth < 290 || textScale > 1.3;
                  final recordBtn = FilledButton.icon(
                    onPressed: _uploading
                        ? null
                        : () => _pickVideo(ImageSource.camera),
                    icon: const Icon(Icons.videocam_outlined, size: 18),
                    label: const Text(
                      'Record Video',
                      overflow: TextOverflow.ellipsis,
                      maxLines: 1,
                    ),
                  );
                  final pickBtn = OutlinedButton.icon(
                    onPressed: _uploading
                        ? null
                        : () => _pickVideo(ImageSource.gallery),
                    icon: const Icon(Icons.photo_library_outlined, size: 17),
                    label: const Text(
                      'Pick Video',
                      overflow: TextOverflow.ellipsis,
                      maxLines: 1,
                    ),
                  );
                  if (compact) {
                    return Column(
                      crossAxisAlignment: CrossAxisAlignment.stretch,
                      children: [
                        recordBtn,
                        const SizedBox(height: 8),
                        pickBtn,
                      ],
                    );
                  }
                  return Row(
                    children: [
                      Expanded(child: recordBtn),
                      const SizedBox(width: 10),
                      Expanded(child: pickBtn),
                    ],
                  );
                },
              ),
            ],
          ),
        ),

        const SizedBox(height: 14),

        // Target Robot Hand pills
        const _SectionLabel('TARGET ROBOT HAND'),
        const SizedBox(height: 8),
        Wrap(
          spacing: 8,
          runSpacing: 8,
          children: _handAssets.map((asset) {
            final isSelected = asset.slug == _selectedHandAsset;
            return InkWell(
              borderRadius: BorderRadius.circular(10),
              onTap: () => setState(() => _selectedHandAsset = asset.slug),
              child: Container(
                padding:
                    const EdgeInsets.symmetric(horizontal: 12, vertical: 9),
                decoration: BoxDecoration(
                  color: isSelected
                      ? _Palette.brand.withValues(alpha: 0.14)
                      : _Palette.surface,
                  borderRadius: BorderRadius.circular(10),
                  border: Border.all(
                    color: isSelected
                        ? _Palette.brand.withValues(alpha: 0.55)
                        : _Palette.borderDefault,
                  ),
                ),
                child: Row(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    Container(
                      width: 7,
                      height: 7,
                      decoration: BoxDecoration(
                        shape: BoxShape.circle,
                        color:
                            isSelected ? _Palette.brandBright : _Palette.text3,
                      ),
                    ),
                    const SizedBox(width: 8),
                    Text(
                      asset.name,
                      style: TextStyle(
                        fontSize: 13,
                        fontWeight: FontWeight.w600,
                        color:
                            isSelected ? _Palette.brandBright : _Palette.text1,
                      ),
                    ),
                  ],
                ),
              ),
            );
          }).toList(),
        ),

        const SizedBox(height: 14),

        // Pipeline Mode + visual 4-stage preview
        _SurfaceCard(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              Row(
                children: [
                  const Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text(
                          'Full Pipeline (WiLoR → RL → PiZero VLA)',
                          style: TextStyle(
                            fontSize: 13.5,
                            fontWeight: FontWeight.w600,
                            color: _Palette.text1,
                          ),
                        ),
                        SizedBox(height: 2),
                        Text(
                          'Turn off to extract 3D hands only and batch-train later.',
                          style: TextStyle(
                            fontSize: 11.5,
                            color: _Palette.text2,
                          ),
                        ),
                      ],
                    ),
                  ),
                  Switch.adaptive(
                    value: _runFullPipeline,
                    activeTrackColor: _Palette.brand,
                    onChanged: (val) => setState(() => _runFullPipeline = val),
                  ),
                ],
              ),
              const SizedBox(height: 12),
              Row(
                children: [
                  const Expanded(
                    child: _StagePreviewChip(
                      num: '01',
                      label: 'Screen',
                      active: true,
                    ),
                  ),
                  const SizedBox(width: 6),
                  const Expanded(
                    child: _StagePreviewChip(
                      num: '02',
                      label: 'WiLoR',
                      active: true,
                      neural: true,
                    ),
                  ),
                  const SizedBox(width: 6),
                  Expanded(
                    child: _StagePreviewChip(
                      num: '03',
                      label: 'RL Sim',
                      active: _runFullPipeline,
                      neural: true,
                    ),
                  ),
                  const SizedBox(width: 6),
                  Expanded(
                    child: _StagePreviewChip(
                      num: '04',
                      label: 'PiZero',
                      active: _runFullPipeline,
                      neural: true,
                    ),
                  ),
                ],
              ),
            ],
          ),
        ),

        const SizedBox(height: 14),

        // Optional metadata (compact 2-column row)
        const _SectionLabel('LABELS (OPTIONAL)'),
        const SizedBox(height: 8),
        Row(
          children: [
            Expanded(
              child: TextField(
                controller: _taskCtrl,
                decoration: const InputDecoration(
                  labelText: 'Task label',
                  hintText: 'kitchen-jar-grasp',
                ),
              ),
            ),
            const SizedBox(width: 10),
            Expanded(
              child: TextField(
                controller: _titleCtrl,
                decoration: const InputDecoration(
                  labelText: 'Clip title',
                  hintText: 'Take 1',
                ),
              ),
            ),
          ],
        ),

        const SizedBox(height: 16),

        // Primary CTA
        FilledButton.icon(
          onPressed: _uploading || _selectedPath == null ? null : _uploadSelected,
          icon: _uploading
              ? const SizedBox(
                  width: 17,
                  height: 17,
                  child: CircularProgressIndicator(
                    strokeWidth: 2,
                    color: _Palette.brandInk,
                  ),
                )
              : const Icon(Icons.rocket_launch_outlined, size: 18),
          label: Text(
            _runFullPipeline
                ? 'Upload & Run RL → VLA'
                : 'Upload & Extract WiLoR',
          ),
        ),

        if (_statusMessage != null) ...[
          const SizedBox(height: 10),
          Container(
            padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 9),
            decoration: BoxDecoration(
              color: _Palette.rose.withValues(alpha: 0.12),
              borderRadius: BorderRadius.circular(10),
              border: Border.all(color: _Palette.rose.withValues(alpha: 0.35)),
            ),
            child: Text(
              _statusMessage!,
              style: const TextStyle(color: _Palette.rose, fontSize: 12.5),
            ),
          ),
        ],
      ],
    );
  }

  Widget _buildDemosTab() {
    return Column(
      children: [
        Padding(
          padding: const EdgeInsets.fromLTRB(16, 14, 16, 6),
          child: Row(
            children: [
              const Text(
                'Demonstrations',
                style: TextStyle(
                  fontSize: 16,
                  fontWeight: FontWeight.w700,
                  letterSpacing: -0.3,
                  color: _Palette.text1,
                ),
              ),
              const SizedBox(width: 8),
              _MetricChip('${_videos.length}'),
              const Spacer(),
              _MetricChip(_selectedHandAsset, accent: _Palette.indigoBright),
            ],
          ),
        ),
        Expanded(
          child: RefreshIndicator(
            color: _Palette.brand,
            onRefresh: _refreshServer,
            child: _videos.isEmpty
                ? ListView(
                    padding: const EdgeInsets.all(28),
                    children: const [
                      Center(
                        child: Text(
                          'No demonstrations uploaded yet.\nRecord or pick a clip in Capture.',
                          textAlign: TextAlign.center,
                          style: TextStyle(color: _Palette.text2, height: 1.5),
                        ),
                      ),
                    ],
                  )
                : ListView.separated(
                    padding: const EdgeInsets.fromLTRB(16, 8, 16, 16),
                    itemCount: _videos.length,
                    separatorBuilder: (_, _) => const SizedBox(height: 10),
                    itemBuilder: (context, idx) {
                      final video = _videos[idx];
                      final checked = _selectedVideoIds.contains(video.id);
                      return _SurfaceCard(
                        highlighted: checked,
                        padding: const EdgeInsets.symmetric(
                          horizontal: 10,
                          vertical: 10,
                        ),
                        child: InkWell(
                          borderRadius: BorderRadius.circular(10),
                          onTap: () async {
                            await Navigator.of(context).push(
                              MaterialPageRoute<void>(
                                builder: (_) => VideoPipelineScreen(
                                  apiClient: widget.apiClient,
                                  initialVideo: video,
                                  defaultHandAsset: _selectedHandAsset,
                                ),
                              ),
                            );
                            unawaited(_refreshServer());
                          },
                          child: Row(
                            children: [
                              Checkbox(
                                value: checked,
                                activeColor: _Palette.brand,
                                checkColor: _Palette.brandInk,
                                side: const BorderSide(
                                  color: _Palette.borderDefault,
                                ),
                                onChanged: video.wilorReady
                                    ? (v) => setState(() {
                                          if (v == true) {
                                            _selectedVideoIds.add(video.id);
                                          } else {
                                            _selectedVideoIds.remove(video.id);
                                          }
                                        })
                                    : null,
                              ),
                              Expanded(
                                child: Column(
                                  crossAxisAlignment: CrossAxisAlignment.start,
                                  children: [
                                    Text(
                                      video.title,
                                      overflow: TextOverflow.ellipsis,
                                      style: const TextStyle(
                                        fontSize: 14,
                                        fontWeight: FontWeight.w600,
                                        color: _Palette.text1,
                                      ),
                                    ),
                                    const SizedBox(height: 6),
                                    Wrap(
                                      spacing: 6,
                                      runSpacing: 4,
                                      children: [
                                        if (video.taskLabel.isNotEmpty)
                                          _MetricChip(video.taskLabel),
                                        _StageDotPill('WiLoR', video.wilorReady),
                                        _StageDotPill('RL', video.rlReady),
                                        _StageDotPill('VLA', video.vlaReady),
                                      ],
                                    ),
                                  ],
                                ),
                              ),
                              const Icon(
                                Icons.chevron_right,
                                color: _Palette.text3,
                                size: 20,
                              ),
                            ],
                          ),
                        ),
                      );
                    },
                  ),
          ),
        ),
        if (_selectedVideoIds.isNotEmpty)
          SafeArea(
            top: false,
            child: Padding(
              padding: const EdgeInsets.fromLTRB(16, 4, 16, 12),
              child: SizedBox(
                width: double.infinity,
                child: FilledButton.icon(
                  onPressed: _launchMultiVideoTraining,
                  icon: const Icon(Icons.model_training_outlined, size: 18),
                  label: Text(
                    'Train Multi-Video RL → VLA (${_selectedVideoIds.length})',
                  ),
                ),
              ),
            ),
          ),
      ],
    );
  }
}

class VideoPipelineScreen extends StatefulWidget {
  const VideoPipelineScreen({
    super.key,
    required this.apiClient,
    required this.initialVideo,
    required this.defaultHandAsset,
  });

  final CrowdegoApiClient apiClient;
  final VideoItem initialVideo;
  final String defaultHandAsset;

  @override
  State<VideoPipelineScreen> createState() => _VideoPipelineScreenState();
}

class _VideoPipelineScreenState extends State<VideoPipelineScreen> {
  late VideoItem _video;
  Timer? _pollTimer;
  bool _enqueueing = false;
  String? _error;

  @override
  void initState() {
    super.initState();
    _video = widget.initialVideo;
    _maybeStartPolling();
  }

  @override
  void dispose() {
    _pollTimer?.cancel();
    super.dispose();
  }

  void _maybeStartPolling() {
    _pollTimer?.cancel();
    if (!_video.hasActiveRuns) return;
    _pollTimer = Timer.periodic(
      const Duration(seconds: 2),
      (_) => unawaited(_refresh()),
    );
  }

  Future<void> _refresh() async {
    try {
      final latest = await widget.apiClient.fetchVideo(_video.id);
      if (!mounted) return;
      setState(() {
        _video = latest;
        _error = null;
      });
      if (!_video.hasActiveRuns) {
        _pollTimer?.cancel();
      }
    } catch (err) {
      if (!mounted) return;
      setState(() => _error = err.toString());
    }
  }

  Future<void> _runRlToVla() async {
    setState(() {
      _enqueueing = true;
      _error = null;
    });
    try {
      await widget.apiClient.enqueueVlaPipeline(
        _video.id,
        handAsset: widget.defaultHandAsset,
      );
      await _refresh();
      _maybeStartPolling();
    } catch (err) {
      if (!mounted) return;
      setState(() => _error = err.toString());
    } finally {
      if (mounted) setState(() => _enqueueing = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final screenRun = _video.latestRun('egocentric_classify') ??
        _video.latestRun('hand_detect');
    final wilorRun = _video.latestRun('wilor_hands');
    final rlRun = _video.latestRun('supermimic_policy');
    final vlaRun = _video.latestRun('vla_policy');

    final stages = <(String, String, RunItem?)>[
      ('01', '1. Hand & Ego Screen', screenRun),
      ('02', '2. WiLoR 3D Hands', wilorRun),
      ('03', '3. SuperMimic RL Sim', rlRun),
      ('04', '4. PiZero VLA Trainer', vlaRun),
    ];

    return Scaffold(
      appBar: AppBar(
        title: Text(
          _video.title,
          overflow: TextOverflow.ellipsis,
          style: const TextStyle(fontSize: 16, fontWeight: FontWeight.w700),
        ),
        actions: [
          IconButton(
            tooltip: 'Refresh status',
            icon: const Icon(Icons.refresh, size: 20),
            onPressed: _refresh,
          ),
        ],
        bottom: const PreferredSize(
          preferredSize: Size.fromHeight(1),
          child: Divider(height: 1, thickness: 1, color: _Palette.borderSubtle),
        ),
      ),
      body: ListView(
        padding: const EdgeInsets.all(16),
        children: [
          for (var i = 0; i < stages.length; i++)
            _TimelineStageCard(
              num: stages[i].$1,
              title: stages[i].$2,
              run: stages[i].$3,
              isLast: i == stages.length - 1,
            ),
          const SizedBox(height: 12),
          if (!(_video.vlaReady || _video.hasActiveRuns))
            FilledButton.icon(
              onPressed: _enqueueing ? null : _runRlToVla,
              icon: const Icon(Icons.play_arrow, size: 19),
              label: const Text('Run RL → PiZero VLA'),
            ),
          if (_video.vlaCheckpointUrl != null) ...[
            const SizedBox(height: 4),
            _SurfaceCard(
              highlighted: true,
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Row(
                    children: [
                      const Icon(
                        Icons.verified_outlined,
                        color: _Palette.brandBright,
                        size: 18,
                      ),
                      const SizedBox(width: 8),
                      const Expanded(
                        child: Text(
                          'PiZero VLA Checkpoint Ready',
                          style: TextStyle(
                            fontWeight: FontWeight.w700,
                            fontSize: 14,
                            color: _Palette.brandBright,
                          ),
                        ),
                      ),
                      IconButton(
                        visualDensity: VisualDensity.compact,
                        tooltip: 'Copy URL',
                        onPressed: () {
                          unawaited(
                            Clipboard.setData(
                              ClipboardData(
                                text:
                                    '${widget.apiClient.baseUrl}${_video.vlaCheckpointUrl}',
                              ),
                            ),
                          );
                        },
                        icon: const Icon(
                          Icons.copy_outlined,
                          size: 16,
                          color: _Palette.text2,
                        ),
                      ),
                    ],
                  ),
                  const SizedBox(height: 6),
                  SelectableText(
                    '${widget.apiClient.baseUrl}${_video.vlaCheckpointUrl}',
                    style: const TextStyle(
                      fontSize: 11.5,
                      color: _Palette.text2,
                      height: 1.4,
                    ),
                  ),
                ],
              ),
            ),
          ],
          if (_error != null) ...[
            const SizedBox(height: 10),
            Text(
              _error!,
              style: const TextStyle(color: _Palette.rose, fontSize: 12.5),
            ),
          ],
        ],
      ),
    );
  }
}

class TrainingJobScreen extends StatefulWidget {
  const TrainingJobScreen({
    super.key,
    required this.apiClient,
    required this.initialJob,
  });

  final CrowdegoApiClient apiClient;
  final TrainingJobItem initialJob;

  @override
  State<TrainingJobScreen> createState() => _TrainingJobScreenState();
}

class _TrainingJobScreenState extends State<TrainingJobScreen> {
  late TrainingJobItem _job;
  Timer? _pollTimer;

  @override
  void initState() {
    super.initState();
    _job = widget.initialJob;
    if (_job.isActive) {
      _pollTimer = Timer.periodic(
        const Duration(seconds: 2),
        (_) => unawaited(_refresh()),
      );
    }
  }

  @override
  void dispose() {
    _pollTimer?.cancel();
    super.dispose();
  }

  Future<void> _refresh() async {
    try {
      final latest = await widget.apiClient.fetchTrainingJob(_job.id);
      if (!mounted) return;
      setState(() => _job = latest);
      if (!_job.isActive) _pollTimer?.cancel();
    } catch (_) {}
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: Text(
          _job.name,
          overflow: TextOverflow.ellipsis,
          style: const TextStyle(fontSize: 16, fontWeight: FontWeight.w700),
        ),
        actions: [
          IconButton(icon: const Icon(Icons.refresh), onPressed: _refresh),
        ],
        bottom: const PreferredSize(
          preferredSize: Size.fromHeight(1),
          child: Divider(height: 1, thickness: 1, color: _Palette.borderSubtle),
        ),
      ),
      body: ListView(
        padding: const EdgeInsets.all(16),
        children: [
          _SurfaceCard(
            highlighted: _job.status == 'succeeded',
            child: Row(
              children: [
                Expanded(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(
                        'Status: ${_job.status}',
                        style: const TextStyle(
                          fontWeight: FontWeight.w700,
                          fontSize: 14,
                          color: _Palette.text1,
                        ),
                      ),
                      const SizedBox(height: 3),
                      Text(
                        'Target hand: ${_job.handAsset}',
                        style: const TextStyle(
                          fontSize: 12.5,
                          color: _Palette.text2,
                        ),
                      ),
                    ],
                  ),
                ),
                if (_job.isActive)
                  const SizedBox(
                    width: 20,
                    height: 20,
                    child: CircularProgressIndicator(
                      strokeWidth: 2,
                      color: _Palette.indigoBright,
                    ),
                  )
                else
                  const Icon(
                    Icons.check_circle,
                    color: _Palette.brandBright,
                    size: 22,
                  ),
              ],
            ),
          ),
          if (_job.summary.isNotEmpty) ...[
            const SizedBox(height: 12),
            _SurfaceCard(
              child: Wrap(
                spacing: 8,
                runSpacing: 8,
                children: _job.summary.entries
                    .map((e) => _MetricChip('${e.key}: ${e.value}'))
                    .toList(),
              ),
            ),
          ],
          if (_job.vlaCheckpointUrl != null) ...[
            const SizedBox(height: 12),
            _SurfaceCard(
              highlighted: true,
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  const Text(
                    'PiZero VLA Policy (.pt)',
                    style: TextStyle(
                      fontWeight: FontWeight.w700,
                      color: _Palette.brandBright,
                    ),
                  ),
                  const SizedBox(height: 4),
                  SelectableText(
                    '${widget.apiClient.baseUrl}${_job.vlaCheckpointUrl}',
                    style: const TextStyle(fontSize: 12, color: _Palette.text2),
                  ),
                ],
              ),
            ),
          ],
          if (_job.error.isNotEmpty) ...[
            const SizedBox(height: 12),
            Text(
              _job.error,
              style: const TextStyle(color: _Palette.rose, fontSize: 12.5),
            ),
          ],
        ],
      ),
    );
  }
}

class _SurfaceCard extends StatelessWidget {
  const _SurfaceCard({
    required this.child,
    this.highlighted = false,
    this.padding = const EdgeInsets.all(14),
  });

  final Widget child;
  final bool highlighted;
  final EdgeInsetsGeometry padding;

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: padding,
      decoration: BoxDecoration(
        color: highlighted
            ? Color.alphaBlend(
                _Palette.brand.withValues(alpha: 0.06),
                _Palette.surface,
              )
            : _Palette.surface,
        borderRadius: BorderRadius.circular(14),
        border: Border.all(
          color: highlighted
              ? _Palette.brand.withValues(alpha: 0.42)
              : _Palette.borderSubtle,
        ),
      ),
      child: child,
    );
  }
}

class _SectionLabel extends StatelessWidget {
  const _SectionLabel(this.text);
  final String text;

  @override
  Widget build(BuildContext context) {
    return Text(
      text,
      style: const TextStyle(
        fontSize: 11,
        fontWeight: FontWeight.w700,
        letterSpacing: 0.8,
        color: _Palette.text3,
      ),
    );
  }
}

class _StagePreviewChip extends StatelessWidget {
  const _StagePreviewChip({
    required this.num,
    required this.label,
    required this.active,
    this.neural = false,
  });

  final String num;
  final String label;
  final bool active;
  final bool neural;

  @override
  Widget build(BuildContext context) {
    final accent = neural ? _Palette.indigoBright : _Palette.brandBright;
    return Opacity(
      opacity: active ? 1.0 : 0.36,
      child: Container(
        padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 7),
        decoration: BoxDecoration(
          color: _Palette.bg,
          borderRadius: BorderRadius.circular(9),
          border: Border.all(
            color: active
                ? accent.withValues(alpha: 0.4)
                : _Palette.borderSubtle,
          ),
        ),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(
              num,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: TextStyle(
                fontSize: 10,
                fontWeight: FontWeight.w600,
                color: active ? accent : _Palette.text3,
              ),
            ),
            const SizedBox(height: 1),
            Text(
              label,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: const TextStyle(
                fontSize: 11.5,
                fontWeight: FontWeight.w600,
                color: _Palette.text1,
              ),
            ),
          ],
        ),
      ),
    );
  }
}

class _MetricChip extends StatelessWidget {
  const _MetricChip(this.label, {this.accent});

  final String label;
  final Color? accent;

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 3),
      decoration: BoxDecoration(
        color: _Palette.elevated,
        borderRadius: BorderRadius.circular(6),
        border: Border.all(color: _Palette.borderSubtle),
      ),
      child: Text(
        label,
        style: TextStyle(
          fontSize: 11,
          fontWeight: FontWeight.w600,
          color: accent ?? _Palette.text2,
        ),
      ),
    );
  }
}

class _StageDotPill extends StatelessWidget {
  const _StageDotPill(this.label, this.done);

  final String label;
  final bool done;

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 7, vertical: 3),
      decoration: BoxDecoration(
        color: done
            ? _Palette.brand.withValues(alpha: 0.14)
            : _Palette.elevated,
        borderRadius: BorderRadius.circular(6),
        border: Border.all(
          color: done
              ? _Palette.brand.withValues(alpha: 0.35)
              : _Palette.borderSubtle,
        ),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          Container(
            width: 5.5,
            height: 5.5,
            decoration: BoxDecoration(
              shape: BoxShape.circle,
              color: done ? _Palette.brandBright : _Palette.text3,
            ),
          ),
          const SizedBox(width: 5),
          Text(
            label,
            style: TextStyle(
              fontSize: 11,
              fontWeight: FontWeight.w600,
              color: done ? _Palette.brandBright : _Palette.text3,
            ),
          ),
        ],
      ),
    );
  }
}

class _TimelineStageCard extends StatelessWidget {
  const _TimelineStageCard({
    required this.num,
    required this.title,
    required this.run,
    required this.isLast,
  });

  final String num;
  final String title;
  final RunItem? run;
  final bool isLast;

  @override
  Widget build(BuildContext context) {
    final status = run?.status ?? 'not_queued';
    final color = switch (status) {
      'succeeded' => _Palette.brandBright,
      'running' => _Palette.indigoBright,
      'failed' => _Palette.rose,
      'queued' || 'waiting' => _Palette.amber,
      _ => _Palette.text3,
    };
    final icon = switch (status) {
      'succeeded' => Icons.check,
      'running' => Icons.autorenew,
      'failed' => Icons.close,
      'queued' || 'waiting' => Icons.schedule,
      _ => Icons.circle_outlined,
    };

    final chips = <String>[];
    if (run != null) {
      const labels = <String, String>{
        'viewpoint': '',
        'hands_detected': '',
        'track_return': 'track ',
        'tip_error_mm': 'tip ',
        'flow_loss': 'loss ',
        'vla_track_return': '',
        'vla_tip_error_mm': '',
      };
      for (final entry in labels.entries) {
        final v = run!.summary[entry.key];
        if (v != null && v.toString().isNotEmpty) {
          final suffix =
              entry.key == 'tip_error_mm' && !v.toString().contains('mm')
                  ? ' mm'
                  : '';
          chips.add('${entry.value}$v$suffix');
        }
      }
    }

    return IntrinsicHeight(
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          SizedBox(
            width: 30,
            child: Column(
              children: [
                Container(
                  width: 24,
                  height: 24,
                  margin: const EdgeInsets.only(top: 12),
                  decoration: BoxDecoration(
                    shape: BoxShape.circle,
                    color: color.withValues(alpha: 0.16),
                    border: Border.all(color: color.withValues(alpha: 0.6)),
                  ),
                  child: Icon(icon, size: 13, color: color),
                ),
                if (!isLast)
                  Expanded(
                    child: Container(
                      width: 1.5,
                      margin: const EdgeInsets.symmetric(vertical: 4),
                      color: status == 'succeeded'
                          ? _Palette.brand.withValues(alpha: 0.35)
                          : _Palette.borderSubtle,
                    ),
                  ),
              ],
            ),
          ),
          const SizedBox(width: 10),
          Expanded(
            child: Padding(
              padding: EdgeInsets.only(bottom: isLast ? 0 : 10),
              child: _SurfaceCard(
                highlighted: status == 'succeeded' && num == '04',
                padding: const EdgeInsets.all(12),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Row(
                      children: [
                        Expanded(
                          child: Text(
                            title,
                            style: const TextStyle(
                              fontSize: 13.5,
                              fontWeight: FontWeight.w600,
                              color: _Palette.text1,
                            ),
                          ),
                        ),
                        _MetricChip(status, accent: color),
                      ],
                    ),
                    if (chips.isNotEmpty) ...[
                      const SizedBox(height: 8),
                      Wrap(
                        spacing: 6,
                        runSpacing: 6,
                        children: chips.map(_MetricChip.new).toList(),
                      ),
                    ],
                  ],
                ),
              ),
            ),
          ),
        ],
      ),
    );
  }
}
