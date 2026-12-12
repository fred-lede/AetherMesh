    const topMetrics = document.getElementById('top-metrics');
    const providers = document.getElementById('providers');
    const cloudProviders = document.getElementById('cloud-providers');
    const alerts = document.getElementById('alerts');
    const nodesTable = document.getElementById('nodes-table');
    const rerankTable = document.getElementById('rerank-table');
    const modelFallbackTable = document.getElementById('model-fallback-table');
    const gpusTable = document.getElementById('gpus-table');
    const workersTable = document.getElementById('workers-table');
    const modelsTable = document.getElementById('models-table');
    const tasksTable = document.getElementById('tasks-table');
    const errorCodesTable = document.getElementById('error-codes-table');
    const endpointLatencyTable = document.getElementById('endpoint-latency-table');
    const gpuOsPanel = document.getElementById('gpu-os-panel');
    const multiAgentStats = document.getElementById('multi-agent-stats');
    const securityStats = document.getElementById('security-stats');
    const observabilityStats = document.getElementById('observability-stats');
    const updated = document.getElementById('updated');
    const requestMetricsCards = document.getElementById('request-metrics-cards');
    const providerMetricsTable = document.getElementById('provider-metrics-table');
    const routingProviders = document.getElementById('routing-providers');
    const modelAliasTable = document.getElementById('model-alias-table');
    const routingOverridesTable = document.getElementById('routing-overrides-table');
    const routingAuditTable = document.getElementById('routing-audit-table');
    const routingModeLabel = document.getElementById('routing-mode-label');
    const routingModeDetail = document.getElementById('routing-mode-detail');
    const routingFallbackDetail = document.getElementById('routing-fallback-detail');
    const localOnlyButton = document.getElementById('local-only-button');
    const enableAllProvidersButton = document.getElementById('enable-all-providers-button');
    const providerHealthGrid = document.getElementById('provider-health-grid');
    const overallHealth = document.getElementById('overall-health');
    const routingOperationStatus = document.getElementById('routing-operation-status');
    let operationStatusTimer = null;
    const _isAdmin = cloudProviders !== null;

    // Chart instances
    let latencyChart = null;
    let requestsChart = null;
    const chartHistory = { latency: [], requests: [], labels: [], gpu: {}, model: {}, workerLoad: {}, requestTotal: null };
    const MAX_HISTORY = 30; // 30 data points (5min / 10s intervals)
    let gpuChart = null;
    let modelChart = null;
    let workerChart = null;
    let latencyDistChart = null;
    let tokensChart = null;
    let ttftChart = null;
    let memoryChart = null;
    let powerChart = null;
    let tempChart = null;
    let errorChart = null;
    let activeChartGroup = 'health';

    function statusClass(status) {
      if (status === true) return 'ok';
      if (status === false) return 'bad';
      const value = String(status || '').toLowerCase();
      if (value === 'healthy' || value === 'ok' || value === '1' || value === 'true') return 'ok';
      if (value === 'degraded' || value === 'stale' || value === 'warn' || value === 'warning') return 'warn';
      return 'bad';
    }

    function formatTime(ts) {
      if (!ts) return '-';
      return new Date(ts * 1000).toLocaleString();
    }

    function timeAgo(ts) {
      const numeric = Number(ts || 0);
      if (!numeric) return 'never';
      const seconds = Math.max(0, Math.floor(Date.now() / 1000 - numeric));
      if (seconds < 60) return `${seconds}s ago`;
      const minutes = Math.floor(seconds / 60);
      if (minutes < 60) return `${minutes}m ago`;
      const hours = Math.floor(minutes / 60);
      if (hours < 48) return `${hours}h ago`;
      return `${Math.floor(hours / 24)}d ago`;
    }

    function escapeHtml(value) {
      return String(value ?? '').replace(/[&<>"']/g, (char) => ({
        '&': '&amp;',
        '<': '&lt;',
        '>': '&gt;',
        '"': '&quot;',
        "'": '&#39;',
      }[char]));
    }

    function escapeJsString(value) {
      return String(value ?? '').replace(/[\\']/g, (char) => `\\${char}`).replace(/\n/g, '\\n').replace(/\r/g, '\\r');
    }

    function formatPercent(value) {
      const numeric = Number(value);
      if (!Number.isFinite(numeric)) return '0.0%';
      return `${(numeric * 100).toFixed(1)}%`;
    }

    function formatLatency(value) {
      const numeric = Number(value || 0);
      return numeric > 0 ? `${numeric.toFixed(0)} ms` : '-';
    }

    function shortDiagnostic(value) {
      const text = String(value || '').replace(/\s+/g, ' ').trim();
      if (!text) return '';
      return text.length > 96 ? `${text.slice(0, 93)}...` : text;
    }

    function formatAuditAction(action) {
      const labels = {
        provider_enabled_changed: 'Provider toggle',
        local_only_mode_changed: 'Routing mode',
        model_override_set: 'Override set',
        model_override_cleared: 'Override removed',
      };
      return labels[action] || action;
    }

    function formatAuditDetails(event) {
      const details = event.details || {};
      if (event.action === 'provider_enabled_changed') {
        return `${details.provider || '-'} -> ${details.enabled ? 'enabled' : 'disabled'}`;
      }
      if (event.action === 'local_only_mode_changed') {
        return details.enabled ? 'Local only enabled' : 'All providers enabled';
      }
      if (event.action === 'model_override_set') {
        return `${details.model || '-'} -> ${details.provider || '-'}`;
      }
      if (event.action === 'model_override_cleared') {
        return `${details.model || '-'} removed${details.previous_provider ? ` from ${details.previous_provider}` : ''}`;
      }
      return JSON.stringify(details);
    }

    function summarizeError(error) {
      const message = String(error?.message || error || 'Unknown dashboard error');
      if (message.includes('Connection refused') || message.includes('Failed to establish a new connection')) {
        return 'Control plane unavailable on http://127.0.0.1:9200.';
      }
      if (message.includes('Overview API returned')) {
        return message;
      }
      return message.length > 140 ? `${message.slice(0, 137)}...` : message;
    }

    function setOperationStatus(message, level = 'ok') {
      if (!routingOperationStatus) return;
      if (operationStatusTimer) {
        clearTimeout(operationStatusTimer);
        operationStatusTimer = null;
      }
      if (!routingOperationStatus) return;
      routingOperationStatus.className = `operation-status ${level}`;
      routingOperationStatus.textContent = message;
      if (level === 'ok') {
        operationStatusTimer = setTimeout(() => {
          routingOperationStatus.className = 'operation-status';
          routingOperationStatus.textContent = '';
        }, 5000);
      }
    }

    async function parseApiError(response) {
      let detail = `${response.status} ${response.statusText}`.trim();
      try {
        const data = await response.json();
        detail = data.detail || data.message || detail;
      } catch(e) {
        try {
          const text = await response.text();
          if (text) detail = text;
        } catch(_e) {}
      }
      return detail;
    }

    async function mutateDashboard(endpoint, options = {}) {
      const response = await fetch(endpoint, options);
      if (!response.ok) {
        throw new Error(await parseApiError(response));
      }
      if (response.status === 204) return {};
      try {
        return await response.json();
      } catch(e) {
        return {};
      }
    }

    function setButtonBusy(button, busyLabel = 'Working...') {
      if (!button) return () => {};
      const previousText = button.textContent;
      button.disabled = true;
      button.textContent = busyLabel;
      return () => {
        button.disabled = false;
        button.textContent = previousText;
      };
    }

    function metricCard(title, value, detail) {
      return `<div class="card"><h2>${title}</h2><div class="metric">${value}</div><div>${detail}</div></div>`;
    }

    function setChartGroup(group) {
      activeChartGroup = group;
      document.querySelectorAll('[data-chart-tab]').forEach((button) => {
        button.classList.toggle('active', button.dataset.chartTab === group);
      });
      document.querySelectorAll('[data-chart-group]').forEach((card) => {
        const groups = String(card.dataset.chartGroup || '').split(/\s+/);
        card.hidden = !groups.includes(group);
      });
      [
        latencyChart, requestsChart, gpuChart, modelChart, workerChart,
        latencyDistChart, tokensChart, ttftChart, memoryChart, powerChart,
        tempChart, errorChart,
      ].forEach((chart) => {
        if (chart) {
          try { chart.resize(); } catch(e) {}
        }
      });
    }

    function healthCell(label, value, detail, cls = '') {
      return `
        <div class="health-cell">
          <span>${label}</span>
          <strong class="${cls}">${value}</strong>
          ${detail ? `<div class="health-reason">${detail}</div>` : ''}
        </div>
      `;
    }

    function buildProviderSummary(data, providerMetrics, routingProvidersData, cloudList) {
      const providerStatusMap = data.provider_status || {};
      const providerDiagnostics = data.provider_diagnostics || {};
      const cloudByName = Object.fromEntries((cloudList || []).map((item) => [item.name, item]));
      const providerNames = new Set([
        ...Object.keys(providerStatusMap),
        ...Object.keys(providerMetrics || {}),
        ...Object.keys(routingProvidersData || {}),
        ...Object.keys(providerDiagnostics || {}),
        ...Object.keys(cloudByName),
      ]);
      let down = 0;
      let degraded = 0;
      let disabled = 0;

      providerNames.forEach((provider) => {
        const routeState = routingProvidersData[provider] || {};
        const status = providerStatus(provider, routeState, providerStatusMap, cloudByName[provider], providerDiagnostics[provider] || {});
        if (routeState.enabled === false) disabled += 1;
        if (status.cls === 'bad') down += 1;
        if (status.cls === 'warn') degraded += 1;
      });

      return { total: providerNames.size, down, degraded, disabled };
    }

    function renderOverallHealth(data, metrics, requestMetrics, providerSummary) {
      const alertsList = data.alerts || [];
      const actionableAlerts = alertsList.filter((alert) => String(alert.level || '').toLowerCase() !== 'ok');
      const criticalAlerts = alertsList.filter((alert) => String(alert.level || '').toLowerCase() === 'critical');
      const workers = data.workers || [];
      const deadWorkers = workers.filter((worker) => String(worker.status || '').toLowerCase() === 'dead').length;
      const degradedWorkers = workers.filter((worker) => ['degraded', 'stale'].includes(String(worker.status || '').toLowerCase())).length;
      const queueDepth = Number(metrics.queue_length || 0);
      const p95 = Number(metrics.request_latency_ms_p95 || requestMetrics.p95_latency_ms || 0);
      const errorRate = Number(requestMetrics.error_rate ?? 0);
      const queueLimit = Number(metrics.max_worker_queue_size || 0);
      const queuePressure = queueLimit > 0 ? queueDepth / queueLimit : 0;

      let level = 'ok';
      const reasons = [];
      if (criticalAlerts.length || deadWorkers || providerSummary.down) {
        level = 'bad';
        if (criticalAlerts.length) reasons.push(`${criticalAlerts.length} critical alert${criticalAlerts.length === 1 ? '' : 's'}`);
        if (deadWorkers) reasons.push(`${deadWorkers} dead worker${deadWorkers === 1 ? '' : 's'}`);
        if (providerSummary.down) reasons.push(`${providerSummary.down} provider${providerSummary.down === 1 ? '' : 's'} down`);
      }
      if (level !== 'bad' && (actionableAlerts.length || degradedWorkers || providerSummary.degraded || errorRate >= 0.05 || queuePressure >= 0.8 || p95 >= 5000)) {
        level = 'warn';
        if (actionableAlerts.length) reasons.push(`${actionableAlerts.length} active alert${actionableAlerts.length === 1 ? '' : 's'}`);
        if (degradedWorkers) reasons.push(`${degradedWorkers} degraded worker${degradedWorkers === 1 ? '' : 's'}`);
        if (providerSummary.degraded) reasons.push(`${providerSummary.degraded} provider${providerSummary.degraded === 1 ? '' : 's'} degraded`);
        if (errorRate >= 0.05) reasons.push(`${formatPercent(errorRate)} request errors`);
        if (queuePressure >= 0.8) reasons.push(`queue pressure ${Math.round(queuePressure * 100)}%`);
        if (p95 >= 5000) reasons.push(`p95 ${formatLatency(p95)}`);
      }
      if (!reasons.length) reasons.push('No active blockers detected.');

      const title = level === 'bad' ? 'Critical' : level === 'warn' ? 'Degraded' : 'Healthy';
      const alertCls = actionableAlerts.length ? (criticalAlerts.length ? 'bad' : 'warn') : 'ok';
      const providerCls = providerSummary.down ? 'bad' : providerSummary.degraded ? 'warn' : 'ok';
      const workerCls = deadWorkers ? 'bad' : degradedWorkers ? 'warn' : 'ok';
      const queueCls = queuePressure >= 1 ? 'bad' : queuePressure >= 0.8 ? 'warn' : 'ok';
      const latencyCls = p95 >= 5000 ? 'warn' : 'ok';
      const errorCls = errorRate >= 0.05 ? 'warn' : 'ok';

      overallHealth.innerHTML = `
        <div class="health-cell">
          <div class="health-primary">
            <span class="health-dot ${level}"></span>
            <div>
              <div class="health-title ${level}">${title}</div>
              <div class="health-reason">${escapeHtml(reasons.slice(0, 3).join(' · '))}</div>
            </div>
          </div>
        </div>
        ${healthCell('Alerts', actionableAlerts.length, criticalAlerts.length ? `${criticalAlerts.length} critical` : '', alertCls)}
        ${healthCell('Providers', providerSummary.total ? `${Math.max(0, providerSummary.total - providerSummary.down)}/${providerSummary.total}` : '-', providerSummary.total ? (providerSummary.disabled ? `${providerSummary.disabled} disabled` : '') : 'no telemetry', providerCls)}
        ${healthCell('Workers', workers.length ? `${Math.max(0, workers.length - deadWorkers)}/${workers.length}` : '-', workers.length ? (degradedWorkers ? `${degradedWorkers} degraded` : '') : 'none registered', workerCls)}
        ${healthCell('Queue', queueDepth, queueLimit ? `${Math.round(queuePressure * 100)}% of limit` : '', queueCls)}
        ${healthCell('P95 Latency', formatLatency(p95), '', latencyCls)}
        ${healthCell('Error Rate', formatPercent(errorRate), '', errorCls)}
      `;
    }

    function renderDashboardError(error) {
      const rawMessage = String(error?.message || error || 'Unknown dashboard error');
      const summary = escapeHtml(summarizeError(error));
      const message = escapeHtml(rawMessage);
      overallHealth.innerHTML = `
        <div class="health-cell">
          <div class="health-primary">
            <span class="health-dot bad"></span>
            <div>
              <div class="health-title bad">Dashboard Degraded</div>
              <div class="health-reason">${summary}</div>
            </div>
          </div>
        </div>
        ${healthCell('Alerts', 1, 'dashboard fetch failed', 'bad')}
        ${healthCell('Providers', '-', 'unavailable', 'warn')}
        ${healthCell('Workers', '-', 'unavailable', 'warn')}
        ${healthCell('Queue', '-', 'unavailable', 'warn')}
        ${healthCell('P95 Latency', '-', '', 'warn')}
        ${healthCell('Error Rate', '-', '', 'warn')}
      `;
      topMetrics.innerHTML = [
        metricCard('Dashboard', 'Error', 'Control plane or overview API unavailable'),
        metricCard('Next Step', 'Check', 'Start control plane and worker services'),
      ].join('');
      alerts.innerHTML = `<span class="pill"><strong class="bad">critical</strong><span>${message}</span></span>`;
      if (providerHealthGrid) providerHealthGrid.innerHTML = '<span class="pill">Provider health unavailable until overview API responds</span>';
      if (providers) providers.innerHTML = '<span class="pill">No provider telemetry available</span>';
      if (cloudProviders) cloudProviders.innerHTML = '';
      if (requestMetricsCards) requestMetricsCards.innerHTML = '';
      if (providerMetricsTable) providerMetricsTable.innerHTML = '<tr><td colspan="6">No provider metrics available.</td></tr>';
      if (routingProviders) routingProviders.innerHTML = '<span class="pill">Routing controls unavailable</span>';
      if (routingOverridesTable) routingOverridesTable.innerHTML = '<tr><td colspan="3">No routing data available.</td></tr>';
      updated.textContent = `Dashboard error: ${summary}`;
      setChartGroup(activeChartGroup);
    }

    function diagnosticAgeSeconds(timestamp) {
      const value = Number(timestamp || 0);
      if (!value) return Infinity;
      return Math.max(0, (Date.now() / 1000) - value);
    }

    function providerStatus(provider, routeState, providerStatusMap, cloudState, diagnostic = {}) {
      const enabled = routeState?.enabled !== false;
      const routeHealthy = routeState?.healthy;
      const telemetryHealthy = providerStatusMap[provider];
      const cloudHealthy = cloudState?.ok;
      const configured = !cloudState || cloudState.status !== 'not_configured';
      const consecutiveErrors = Number(diagnostic.consecutive_errors || 0);
      const lastError = String(diagnostic.last_error_message || '').toLowerCase();
      const staleError = diagnosticAgeSeconds(diagnostic.last_error_at) >= 600;
      const hasPassingProbe = cloudHealthy === true || routeHealthy === true;
      const canRecover = staleError && hasPassingProbe;
      const cooldownRemaining = Number(routeState?.cooldown_remaining_s || 0);
      const lastSuccessAt = Number(diagnostic.last_success_at || 0);
      const lastErrorAt = Number(diagnostic.last_error_at || 0);

      if (cooldownRemaining > 0) {
        return { cls: 'warn', label: 'cooldown', reason: `Temporarily skipped for ${Math.ceil(cooldownRemaining)}s after provider failure.` };
      }

      if (!enabled) return { cls: 'bad', label: 'disabled', reason: 'Routing is manually disabled.' };
      if (configured === false) return { cls: 'warn', label: 'not configured', reason: cloudState?.message || 'API key is not configured.' };
      if (hasPassingProbe && consecutiveErrors === 0 && (!lastErrorAt || lastSuccessAt >= lastErrorAt || routeHealthy === true || cloudHealthy === true)) {
        return { cls: 'ok', label: 'healthy', reason: 'Provider is enabled and passing available health checks.' };
      }
      if (lastError.includes('model_not_found') || lastError.includes('404') || lastError.includes('not found')) {
        return { cls: 'warn', label: 'model unavailable', reason: 'Requested model was not available from this provider; local fallback should handle new requests.' };
      }
      if (lastError.includes('bad gateway') || lastError.includes('502')) {
        return { cls: 'warn', label: 'upstream gateway', reason: 'Provider gateway returned 502; local fallback should handle new requests.' };
      }
      if (lastError.includes('provider_rate_limited') || lastError.includes('rate limit') || lastError.includes('429')) {
        if (canRecover) {
          return { cls: 'warn', label: 'recovering', reason: 'Last rate-limit error is stale and the latest health probe is passing.' };
        }
        return { cls: 'warn', label: 'throttled', reason: 'Provider is rate limited; local fallback should handle new requests.' };
      }
      if (lastError.includes('provider_timeout') || lastError.includes('read timed out') || lastError.includes('timeout')) {
        if (canRecover) {
          return { cls: 'warn', label: 'recovering', reason: 'Last timeout is stale and the latest health probe is passing.' };
        }
        return { cls: 'warn', label: 'timeout', reason: 'Provider timed out; local fallback should handle new requests.' };
      }
      if (consecutiveErrors > 0 && canRecover) {
        return { cls: 'warn', label: 'recovering', reason: 'Recent provider failures are stale and health telemetry is passing.' };
      }
      if (consecutiveErrors >= 3) {
        return { cls: 'bad', label: 'failing', reason: `${consecutiveErrors} consecutive provider failures.` };
      }
      if (routeHealthy === false || telemetryHealthy === false || cloudHealthy === false) {
        const reason = cloudState?.message || cloudState?.status || 'Health telemetry reports failure.';
        return { cls: 'bad', label: 'unhealthy', reason };
      }
      if (consecutiveErrors > 0) {
        return { cls: 'warn', label: 'degraded', reason: `${consecutiveErrors} recent provider failure${consecutiveErrors === 1 ? '' : 's'}.` };
      }
      if (routeHealthy === undefined && telemetryHealthy === undefined && cloudHealthy === undefined) {
        return { cls: 'warn', label: 'no telemetry', reason: 'No provider health signal has been reported yet.' };
      }
      return { cls: 'ok', label: 'healthy', reason: 'Provider is enabled and passing available health checks.' };
    }

    function renderProviderHealthCards(data, providerMetrics, routingProvidersData, cloudList) {
      if (!providerHealthGrid) return;
      const providerStatusMap = data.provider_status || {};
      const providerDiagnostics = data.provider_diagnostics || {};
      const cloudByName = Object.fromEntries((cloudList || []).map((item) => [item.name, item]));
      const providerNames = new Set([
        ...Object.keys(providerStatusMap),
        ...Object.keys(providerMetrics || {}),
        ...Object.keys(routingProvidersData || {}),
        ...Object.keys(providerDiagnostics || {}),
        ...Object.keys(cloudByName),
      ]);

      if (providerNames.size === 0) {
        providerHealthGrid.innerHTML = '<span class="pill">No provider telemetry yet</span>';
        return;
      }

      providerHealthGrid.innerHTML = [...providerNames].sort().map((provider) => {
        const stats = providerMetrics[provider] || {};
        const routeState = routingProvidersData[provider] || {};
        const cloudState = cloudByName[provider];
        const diagnostic = providerDiagnostics[provider] || {};
        const status = providerStatus(provider, routeState, providerStatusMap, cloudState, diagnostic);
        const enabled = routeState.enabled !== false;
        const requestCount = Number(stats.requests || 0);
        const tokenText = `${Number(stats.total_input_tokens || 0)} in / ${Number(stats.total_output_tokens || 0)} out`;
        const consecutiveErrors = Number(diagnostic.consecutive_errors || 0);
        const lastError = shortDiagnostic(diagnostic.last_error_message);
        const lastSuccessText = timeAgo(diagnostic.last_success_at);
        const lastErrorText = diagnostic.last_error_at ? timeAgo(diagnostic.last_error_at) : 'none';
        const cloudDetail = cloudState
          ? `${cloudState.model_count ?? 0} models${cloudState.base_url ? ` · ${cloudState.base_url}` : ''}`
          : 'local / routing telemetry';

        return `
          <div class="provider-card">
            <div class="provider-top">
              <div>
                <div class="provider-name">${escapeHtml(provider)}</div>
                <div class="provider-sub">${escapeHtml(cloudDetail)}</div>
              </div>
              <span class="${status.cls}">${status.label}</span>
            </div>
            <div class="muted-line">${escapeHtml(status.reason)}</div>
            <div class="provider-matrix">
              <div class="provider-stat"><span>Requests</span><strong>${requestCount}</strong></div>
              <div class="provider-stat"><span>Error Rate</span><strong class="${Number(stats.error_rate || 0) > 0.05 ? 'bad' : 'ok'}">${formatPercent(stats.error_rate)}</strong></div>
              <div class="provider-stat"><span>Avg Latency</span><strong>${formatLatency(stats.avg_latency_ms || routeState.latency_ms || cloudState?.latency_ms)}</strong></div>
              <div class="provider-stat"><span>Tokens</span><strong>${escapeHtml(tokenText)}</strong></div>
            </div>
            <div class="provider-diagnostics">
              <div>Last success: <strong>${escapeHtml(lastSuccessText)}</strong>${diagnostic.last_success_model ? ` · ${escapeHtml(diagnostic.last_success_model)}` : ''}</div>
              <div>Last error: <strong class="${consecutiveErrors ? 'bad' : ''}">${escapeHtml(lastErrorText)}</strong>${lastError ? ` · ${escapeHtml(lastError)}` : ''}</div>
              <div>Consecutive failures: <strong class="${consecutiveErrors ? 'bad' : ''}">${consecutiveErrors}</strong></div>
            </div>
            <div class="provider-actions">
              <span class="muted-line">Route: ${enabled ? 'enabled' : 'disabled'}</span>
              <button onclick="probeProvider(event, '${escapeHtml(escapeJsString(provider))}')" class="btn">Probe</button>
              <button onclick="toggleProvider(event, '${escapeHtml(escapeJsString(provider))}', ${!enabled})" class="btn ${enabled ? 'btn-disable' : 'btn-enable'}">${enabled ? 'Disable' : 'Enable'}</button>
            </div>
          </div>
        `;
      }).join('');
    }

    function renderOverview(data) {
      const metrics = data.metrics || {};

      const vision5m = (metrics.vision_error_rate_5m && metrics.vision_error_rate_5m.model) || { requests: 0, errors: 0, error_rate: 0 };

      topMetrics.innerHTML = [
        metricCard('Requests', metrics.request_total || 0, `avg ${metrics.request_latency_ms_avg || 0} ms, p95 ${metrics.request_latency_ms_p95 || 0} ms, p99 ${metrics.request_latency_ms_p99 || 0} ms`),
        metricCard('Queue Depth', metrics.queue_length || 0, `Redis backend: ${metrics.redis_backend || 'memory'}`),
        metricCard('Vision Errors (5m)', `${(vision5m.error_rate * 100).toFixed(1)}%`, `${vision5m.errors || 0}/${vision5m.requests || 0} failed`),
        metricCard('Nodes', (data.nodes || []).length, `${(data.gpus || []).length} GPUs discovered`),
        metricCard('Workers', (data.workers || []).length, `${(data.models || []).length} models registered`),
      ].join('');

      const cloudList = data.cloud_providers || [];
      if (_isAdmin && cloudList.length === 0) {
        cloudProviders.innerHTML = '<span class="pill">No cloud providers configured</span>';
      } else if (_isAdmin) {
        cloudProviders.innerHTML = cloudList.map(cp => {
          const statusCls = cp.ok ? 'ok' : (cp.status === 'not_configured' ? 'warn' : 'bad');
          const detail = cp.ok
            ? `${cp.model_count || 0} models • ${cp.latency_ms || 0}ms`
            : (cp.message || cp.status);
          return `<span class="pill"><strong>${cp.name}</strong><span class="${statusCls}">${cp.ok ? 'healthy' : cp.status}</span><span style="color: var(--muted); font-size: 0.85rem;">${detail}</span></span>`;
        }).join('');
      }
      if (_isAdmin) {
        renderCredentials(cloudList);
      }
      renderCustomProviders(data);

      if (_isAdmin && !wsPanelInitialized) {
        wsPanelInitialized = true;
        renderWebSearchPanel().catch(() => {});
      }

      alerts.innerHTML = (data.alerts || []).map(alert => (
        `<span class="pill"><strong class="${statusClass(alert.level)}">${alert.level}</strong><span>${alert.message}</span></span>`
      )).join('') || '<span class="pill">No alerts</span>';

      const rm = data.request_metrics || {};
      const pm = data.provider_metrics || {};
      const routingProviderData = (data.routing_status || {}).providers || {};
      const providerSummary = buildProviderSummary(data, pm, routingProviderData, cloudList);
      renderOverallHealth(data, metrics, rm, providerSummary);

      const rmsEl = document.getElementById('request-metrics-summary');
      if (rmsEl) rmsEl.textContent =
        `${rm.total_requests || 0} requests tracked • ${formatPercent(rm.error_rate)} error rate`;
      if (_isAdmin) {
        requestMetricsCards.innerHTML = [
          metricCard('Total Requests', rm.total_requests || 0, `Streaming: ${rm.streaming_requests || 0} | Non-streaming: ${rm.non_streaming_requests || 0}`),
          metricCard('Tokens', `${rm.total_input_tokens || 0} in / ${rm.total_output_tokens || 0} out`, `Ratio: ${((rm.total_output_tokens || 0) / Math.max(1, rm.total_input_tokens || 1) * 100).toFixed(0)}%`),
          metricCard('Avg Latency', `${rm.avg_latency_ms || 0} ms`, `P50: ${rm.p50_latency_ms || 0}ms | P95: ${rm.p95_latency_ms || 0}ms | P99: ${rm.p99_latency_ms || 0}ms`),
          metricCard('Error Rate', formatPercent(rm.error_rate), `${rm.total_errors || 0}/${rm.total_requests || 0} failed`),
        ].join('');

        renderProviderHealthCards(data, pm, routingProviderData, cloudList);
        providerMetricsTable.innerHTML = Object.entries(pm).map(([provider, stats]) => `
          <tr>
            <td><strong>${provider}</strong></td>
            <td>${stats.requests || 0}</td>
            <td class="${(stats.error_rate || 0) > 0.05 ? 'bad' : 'ok'}">${((stats.error_rate || 0) * 100).toFixed(1)}%</td>
            <td>${stats.avg_latency_ms || 0} ms</td>
            <td>${stats.total_input_tokens || 0}</td>
            <td>${stats.total_output_tokens || 0}</td>
          </tr>
        `).join('') || '<tr><td colspan="6">No provider metrics yet.</td></tr>';

        const rs = data.routing_status || {};
        const routingProvs = rs.providers || {};
        const localOnly = Boolean(rs.local_only);
        routingModeLabel.textContent = localOnly ? 'Local only mode' : 'Automatic routing';
        routingModeDetail.textContent = localOnly
          ? 'Only local Ollama routing is enabled. Cloud providers are paused.'
          : 'Local and cloud providers may be used according to routing rules.';
        const fallback = rs.fallback || {};
        const fallbackModel = fallback.resolved_model || fallback.ollama_default_model || 'auto';
        const fallbackProvider = fallback.resolved_provider ? ` via ${fallback.resolved_provider}` : '';
        const fallbackEndpoint = fallback.resolved_base_url ? ` @ ${fallback.resolved_base_url}` : '';
        const fallbackSource = fallback.source === 'configured' ? 'configured' : 'auto';
        const fallbackResort = fallback.ollama_default_model && fallback.ollama_default_model !== fallbackModel
          ? ` · last resort ${fallback.ollama_default_model}` : '';
        routingFallbackDetail.textContent = `Default fallback: ${fallbackModel}${fallbackProvider}${fallbackEndpoint} (${fallbackSource})${fallbackResort}`;
        localOnlyButton.disabled = localOnly;
        enableAllProvidersButton.disabled = !localOnly;
        routingProviders.innerHTML = Object.entries(routingProvs).map(([name, p]) => {
          const enabled = p.enabled;
          const healthy = p.healthy;
          const cooldownRemaining = Number(p.cooldown_remaining_s || 0);
          const inCooldown = cooldownRemaining > 0;
          const statusCls = enabled ? (inCooldown || healthy === false ? 'warn' : 'ok') : 'bad';
          const statusText = enabled ? (inCooldown ? 'cooldown' : (healthy === false ? 'unhealthy' : 'healthy')) : 'disabled';
          const latencyText = inCooldown ? `${Math.ceil(cooldownRemaining)}s left` : `${p.latency_ms || 0}ms`;
          return `
            <div class="routing-control-card">
              <div>
                <div class="routing-provider-name">${escapeHtml(name)}</div>
                <div class="routing-provider-meta">
                  <span class="${statusCls}">${statusText}</span>
                  <span class="muted-line">${latencyText}</span>
                </div>
              </div>
              <button onclick="toggleProvider(event, '${escapeHtml(escapeJsString(name))}', ${!enabled})" class="btn ${enabled ? 'btn-disable' : 'btn-enable'}">${enabled ? 'Disable' : 'Enable'}</button>
            </div>
          `;
        }).join('');
        routingProviders.innerHTML = routingProviders.innerHTML
          ? `<div class="routing-control-grid">${routingProviders.innerHTML}</div>`
          : '<span class="pill">No routing providers configured</span>';

        const modelAliases = rs.model_aliases || [];
        modelAliasTable.innerHTML = modelAliases.map((entry) => {
          const configured = entry.configured !== false;
          const providerClass = configured ? 'ok' : 'bad';
          const workerLabel = entry.worker_label || entry.worker?.base_url || 'not configured';
          const capabilities = Array.isArray(entry.capabilities) && entry.capabilities.length
            ? entry.capabilities.join(', ')
            : 'none';
          return `
            <tr>
              <td class="mono">${escapeHtml(entry.gateway_model || '')}</td>
              <td class="mono">${escapeHtml(entry.prefixed_alias || entry.alias || '')}</td>
              <td class="mono">${escapeHtml(entry.target_model || '')}</td>
              <td><span class="${providerClass}">${escapeHtml(entry.provider || 'unknown')}</span></td>
              <td class="mono">${escapeHtml(workerLabel)}</td>
              <td>${escapeHtml(capabilities)}</td>
            </tr>
          `;
        }).join('') || '<tr><td colspan="6">No model aliases configured.</td></tr>';

        const overrides = rs.model_overrides || {};
        routingOverridesTable.innerHTML = Object.entries(overrides).map(([model, provider]) => `
          <tr>
            <td class="mono">${escapeHtml(model)}</td>
            <td><span class="pill"><strong>${escapeHtml(provider)}</strong></span></td>
            <td><button onclick="removeOverride(event, '${escapeHtml(escapeJsString(model))}')" class="btn btn-danger">Remove</button></td>
          </tr>
        `).join('') || '<tr><td colspan="3">No model overrides set. Requests are routed automatically.</td></tr>';

        const auditEvents = rs.audit_events || [];
        routingAuditTable.innerHTML = auditEvents.slice().reverse().map((event) => `
          <tr>
            <td>${escapeHtml(timeAgo(event.timestamp))}</td>
            <td class="mono">${escapeHtml(event.actor || 'system')}</td>
            <td>${escapeHtml(formatAuditAction(event.action || 'unknown'))}</td>
            <td>${escapeHtml(formatAuditDetails(event))}</td>
          </tr>
        `).join('') || '<tr><td colspan="4">No routing activity recorded yet.</td></tr>';
      }

      if (_isAdmin) {
        nodesTable.innerHTML = (data.nodes || []).map(node => {
          const rerank = node.rerank || {};
          const asr = node.asr || {};
          const rerankText = rerank.endpoints
            ? `<span class="${rerank.healthy ? 'ok' : 'warn'}">${rerank.healthy ? 'online' : 'down'}</span> (${(rerank.endpoints || []).join(', ')})`
            : '-';
          const asrText = asr.engine
            ? `<span class="${asr.healthy ? 'ok' : 'warn'}">${asr.healthy ? 'online' : 'down'}</span><br>${escapeHtml(asr.engine)}<br>${escapeHtml(asr.model || '')}${asr.loaded === true ? '<br>model loaded' : asr.loaded === false ? '<br>model not loaded' : ''}`
            : '-';
          return `
          <tr>
            <td class="mono">${node.node_id}</td>
            <td class="mono">${node.ip}</td>
            <td>${(node.gpus || []).map(gpu => gpu.name).join('<br>') || '-'}</td>
            <td>${(node.workers || []).join(', ') || '-'}</td>
            <td>${rerankText}</td>
            <td>${asrText}</td>
            <td class="${statusClass(node.status)}">${node.status}</td>
          </tr>
        `;
        }).join('') || '<tr><td colspan="7">No nodes registered yet.</td></tr>';

        rerankTable.innerHTML = (data.rerank_pool || []).map(entry => {
          const cooldown = Number(entry.cooldown_s || 0);
          const failures = Number(entry.failures || 0);
          const lastUsed = entry.last_used ? timeAgo(entry.last_used) : '-';
          const health = entry.ok
            ? (entry.in_cooldown ? '<span class="warn">cooldown</span>' : '<span class="ok">online</span>')
            : '<span class="warn">down</span>';
          return `
          <tr>
            <td>${Number.isFinite(Number(entry.priority)) ? Number(entry.priority) + 1 : '-'}</td>
            <td class="mono">${escapeHtml(entry.base_url || '')}</td>
            <td class="mono">${escapeHtml(entry.node_id || 'local')}</td>
            <td>${escapeHtml(entry.gpu_name || '-')}</td>
            <td>${health}</td>
            <td>${failures}</td>
            <td>${cooldown > 0 ? `${cooldown}s` : '-'}</td>
            <td>${lastUsed}</td>
          </tr>
        `;
        }).join('') || '<tr><td colspan="8">No rerank endpoints configured. Set AIIH_RERANK_POOL or register a rerank worker.</td></tr>';

        const fallbacks = data.model_fallbacks || {};
        const fallbackEvents = fallbacks.events || [];
        modelFallbackTable.innerHTML = fallbackEvents.map(event => {
          const reasonClass = event.reason === 'capability' ? 'warn' : 'mono';
          return `
          <tr>
            <td class="mono">${escapeHtml(event.requested_model || '')}</td>
            <td class="mono">${escapeHtml(event.served_model || '')}</td>
            <td class="${reasonClass}">${escapeHtml(event.reason || '')}</td>
            <td class="mono">${escapeHtml(event.worker || event.provider || '-')}</td>
            <td class="mono">${escapeHtml(String(event.router || '').replace(/^https?:\/\//, ''))}</td>
            <td>${event.timestamp ? timeAgo(event.timestamp) : '-'}</td>
          </tr>
        `;
        }).join('') || '<tr><td colspan="6">No substitutions recorded. Every request was served by the model it asked for.</td></tr>';

        gpusTable.innerHTML = (data.gpus || []).map(gpu => {
          const utilization = Number(gpu.utilization || 0);
          const powerWatts = Number(gpu.power_watts ?? gpu.metadata?.power_watts ?? 0);
          const temperature = Number(gpu.temperature || 0);
          return `
          <tr>
            <td class="mono">${gpu.node_id || 'local'}</td>
            <td>${gpu.name}</td>
            <td>${gpu.memory || 0}</td>
            <td>
              <div>${utilization}%</div>
              <div class="status-bar"><span style="width:${Math.min(utilization, 100)}%"></span></div>
            </td>
            <td>${powerWatts.toFixed(1)}W</td>
            <td>${temperature.toFixed(1)}C</td>
          </tr>
        `;
        }).join('') || '<tr><td colspan="6">No GPU telemetry available.</td></tr>';

        workersTable.innerHTML = (data.workers || []).map(worker => {
          const runtime = worker.metadata || {};
          const psCount = Number(runtime.ps_count || 0);
          const psModels = Array.isArray(runtime.ps_models) ? runtime.ps_models : [];
          const processors = Array.isArray(runtime.processors) ? runtime.processors : [];
          const psError = runtime.error ? String(runtime.error) : '';
          let runtimeLabel = 'idle';
          let runtimeClass = 'ok';
          if (psCount > 0 && Number(worker.queue_size || 0) > 0) {
            runtimeLabel = 'running';
            runtimeClass = 'warn';
          } else if (psCount > 0) {
            runtimeLabel = 'loaded';
            runtimeClass = 'ok';
          }
          const processorsText = processors.length ? processors.join(', ') : '-';
          const psCell = psError
            ? `<span class="warn">${psError}</span>`
            : `${psCount} active${psModels.length ? `<br>${psModels.join(', ')}` : ''}${processors.length ? `<br>${processors.join(', ')}` : ''}`;
          return `
          <tr>
            <td class="mono">${worker.worker_id}</td>
            <td class="mono">${worker.base_url}</td>
            <td>${worker.gpu_name} (#${worker.gpu_id})</td>
            <td>${worker.queue_size}</td>
            <td>${(worker.models || []).join(', ') || 'dynamic'}</td>
            <td><span class="${runtimeClass}">${runtimeLabel}</span></td>
            <td>${processorsText}</td>
            <td>${psCell}</td>
            <td>${formatTime(worker.last_heartbeat)}</td>
            <td class="${statusClass(worker.status)}">${worker.status}</td>
          </tr>
        `;
        }).join('') || '<tr><td colspan="10">No workers registered yet.</td></tr>';

        modelsTable.innerHTML = (data.models_enriched || data.models || []).map(model => {
          const configured = model.workers_configured || (model.worker_bindings || []).map(b => `${b.node_id}:${b.port}`);
          const online = model.workers_online || [];
          const workersDisplay = configured.length
            ? `${configured.join(', ')} (${online.length}/${configured.length})`
            : '-';
          return `
          <tr>
            <td>${model.name}</td>
            <td>${model.provider}</td>
            <td>${workersDisplay}</td>
            <td>${(model.capabilities || []).join(', ') || '-'}</td>
          </tr>
        `;
        }).join('') || '<tr><td colspan="4">No models configured.</td></tr>';
      }

      tasksTable.innerHTML = (data.tasks || []).slice(0, 20).map(task => `
        <tr>
          <td class="mono"><a href="/task/${encodeURIComponent(task.task_id)}">${task.task_id}</a></td>
          <td class="${statusClass(task.status)}">${task.status}</td>
          <td>${task.payload?.model || '-'}</td>
          <td>${task.retries || 0}</td>
          <td>${formatTime(task.updated_at)}</td>
        </tr>
      `).join('') || '<tr><td colspan="5">No queued tasks.</td></tr>';


      const errorCodeRows = Object.entries(metrics.error_code_usage || {})
        .sort((a, b) => Number(b[1] || 0) - Number(a[1] || 0));
      errorCodesTable.innerHTML = errorCodeRows.map(([code, count]) => `
        <tr>
          <td class="mono">${code}</td>
          <td>${count}</td>
        </tr>
      `).join('') || '<tr><td colspan="2">No error codes recorded.</td></tr>';

      const endpointLatencyRows = Object.entries(metrics.endpoint_latency || {})
        .sort((a, b) => Number((b[1] || {}).p95_ms || 0) - Number((a[1] || {}).p95_ms || 0));
      endpointLatencyTable.innerHTML = endpointLatencyRows.map(([endpoint, item]) => `
        <tr>
          <td class="mono">${endpoint}</td>
          <td>${Number(item?.requests || 0)}</td>
          <td>${Number(item?.avg_ms || 0).toFixed(1)}</td>
          <td>${Number(item?.p95_ms || 0).toFixed(1)}</td>
          <td>${Number(item?.p99_ms || 0).toFixed(1)}</td>
        </tr>
      `).join('') || '<tr><td colspan="5">No endpoint latency metrics yet.</td></tr>';

      updated.textContent = `Last update: ${new Date().toLocaleTimeString()}`;

      if (_isAdmin) {
        const gpuOs = data.gpu_os || {};
        const devices = gpuOs.devices || [];
        const scheduler = gpuOs.scheduler || {};
        gpuOsPanel.innerHTML = devices.length === 0
          ? '<span class="pill">No GPU devices registered</span>'
          : `<div class="runtime-grid">${devices.map(d => {
              const vramPct = d.vram_used_pct || 0;
              const barColor = vramPct > 80 ? 'var(--bad)' : vramPct > 50 ? 'var(--warn)' : 'var(--good)';
              return `<div class="runtime-card">
                <h4>${escapeHtml(d.name)} (${d.device_id})</h4>
                <div class="stat-row"><span class="label">VRAM</span><span class="value">${d.used_vram_gb} / ${d.total_vram_gb} GB</span></div>
                <div class="vram-bar"><div class="fill" style="width:${vramPct}%;background:${barColor}"></div></div>
                <div class="stat-row"><span class="label">Utilization</span><span class="value">${d.utilization}%</span></div>
                <div class="stat-row"><span class="label">Temp</span><span class="value">${d.temperature}°C</span></div>
                <div class="stat-row"><span class="label">Models</span><span class="value">${(d.models_loaded || []).join(', ') || 'none'}</span></div>
                <div class="stat-row"><span class="label">Health</span><span class="value ${d.healthy ? 'ok' : 'bad'}">${d.healthy ? 'healthy' : 'unhealthy'}</span></div>
              </div>`;
            }).join('')}
            <div class="runtime-card">
              <h4>Scheduler</h4>
              <div class="stat-row"><span class="label">Max VRAM</span><span class="value">${scheduler.max_vram_gb || 0} GB</span></div>
              <div class="stat-row"><span class="label">Loaded Models</span><span class="value">${scheduler.loaded_count || 0}</span></div>
              ${(scheduler.models || []).map(m => `<div class="stat-row"><span class="label">${escapeHtml(m.name)}</span><span class="value">${m.vram_gb} GB, ${m.use_count} uses</span></div>`).join('')}
            </div>
          </div>`;

        const ma = data.multi_agent || {};
        multiAgentStats.innerHTML = `<div class="stat-row"><span class="label">Registered Agents</span><span class="value">${(ma.agents || []).length}</span></div>
          ${(ma.agents || []).map(a => `<div class="stat-row"><span class="label">${escapeHtml(a)}</span></div>`).join('')}
          ${(ma.agents || []).length === 0 ? '<span class="pill">No agents registered</span>' : ''}`;

        const sec = data.security || {};
        const auth = sec.api_key_auth || {};
        securityStats.innerHTML = `<div class="stat-row"><span class="label">API Key Auth</span><span class="value ${auth.enabled ? 'ok' : 'warn'}">${auth.enabled ? 'enabled' : 'disabled'}</span></div>
          <div class="stat-row"><span class="label">Keys Configured</span><span class="value">${auth.key_count || 0}</span></div>
          <div class="stat-row"><span class="label">Rate Limit Buckets</span><span class="value">${sec.rate_limiter_buckets || 0}</span></div>
          <div class="stat-row"><span class="label">Max Text Length</span><span class="value">${(sec.max_text_length || 0).toLocaleString()} chars</span></div>
          <div class="stat-row"><span class="label">Max Messages</span><span class="value">${sec.max_messages || 0}</span></div>`;

        const obs = data.observability || {};
        const obsMetrics = obs.metrics || {};
        const counterKeys = Object.keys(obsMetrics).filter(k => k.startsWith('counter:'));
        const histogramKeys = Object.keys(obsMetrics).filter(k => k.startsWith('histogram:'));
        observabilityStats.innerHTML = `<div class="stat-row"><span class="label">Counters</span><span class="value">${counterKeys.length}</span></div>
          <div class="stat-row"><span class="label">Histograms</span><span class="value">${histogramKeys.length}</span></div>
          ${counterKeys.slice(0, 5).map(k => `<div class="stat-row"><span class="label">${escapeHtml(k.slice(8))}</span><span class="value">${obsMetrics[k]}</span></div>`).join('')}`;
      }

      // Token usage summary
      (async () => {
        const el = document.getElementById('token-usage-summary-dash');
        if (!el) return;
        try {
          const isAdmin = window._userRole === 'admin';
          const url = isAdmin ? '/api/admin/token-usage/summary' : '/api/auth/me/token-usage/summary';
          const resp = await fetch(url);
          if (!resp.ok) { el.innerHTML = ''; return; }
          const s = await resp.json();
          if (!s || s.record_count === 0) { el.innerHTML = '<span class="pill">No usage data</span>'; return; }
          const fmt = (n) => n.toLocaleString();
          el.innerHTML = `<div class="stat-row"><span class="label">Total Tokens</span><span class="value">${fmt(s.total_tokens)}</span></div>
            <div class="stat-row"><span class="label">Requests</span><span class="value">${fmt(s.record_count)}</span></div>`;
        } catch(e) { el.innerHTML = ''; }
      })();

      // Update chart history
      const now = new Date();
      const timeLabel = now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
      const avgLatency = Number(metrics.request_latency_ms_avg || 0);
      const requestTotal = Number(metrics.request_total || 0);

      // Calculate delta requests (approximate)
      const lastTotal = chartHistory.requestTotal ?? requestTotal;
      const deltaRequests = Math.max(0, requestTotal - lastTotal);
      chartHistory.requestTotal = requestTotal;

      // Collect GPU utilization per worker (use worker_id for unique key)
      const workersData = data.workers || [];
      workersData.forEach((w) => {
        const key = w.worker_id || `${w.gpu_name}-${w.gpu_id}`;
        if (!chartHistory.gpu[key]) chartHistory.gpu[key] = [];
        chartHistory.gpu[key].push(Number(w.gpu_utilization || 0));
        if (chartHistory.gpu[key].length > MAX_HISTORY) chartHistory.gpu[key].shift();
      });

      // Collect model usage from metrics
      const modelUsage = metrics.model_usage || {};
      Object.keys(modelUsage).forEach(model => {
        if (!chartHistory.model[model]) chartHistory.model[model] = 0;
        chartHistory.model[model] = Number(modelUsage[model] || 0);
      });

      // Collect worker load from workers
      workersData.forEach(w => {
        const key = w.worker_id || 'unknown';
        const load = Number(w.queue_size || 0);
        chartHistory.workerLoad[key] = load;
      });

      // Latency distribution (store current values for distribution chart)
      chartHistory.latencyDist = {
        avg: avgLatency,
        p50: Number(metrics.request_latency_ms_p50 || Math.round(avgLatency * 0.8)),
        p95: Number(metrics.request_latency_ms_p95 || 0),
        p99: Number(metrics.request_latency_ms_p99 || 0),
      };

      // Tokens per second
      chartHistory.tokensPerSec = Number(metrics.tokens_per_second || 0);

      // Time to first token (TTFT)
      chartHistory.ttft = Number(metrics.time_to_first_token_ms || 0);

      // Error rate (from vision_error_rate_5m)
      const visionStats = metrics.vision_error_rate_5m || {};
      const allStats = visionStats.all_requests || {};
      chartHistory.errorRate = Number(allStats.error_rate || 0) * 100;

      // GPU memory per worker (use worker_id for unique key)
      workersData.forEach((w) => {
        const key = w.worker_id || `${w.gpu_name}-${w.gpu_id}`;
        if (!chartHistory.memory) chartHistory.memory = {};
        chartHistory.memory[key] = Number(w.gpu_memory || 0);
      });

      // GPU power draw (use worker_id for unique key)
      workersData.forEach((w) => {
        const key = w.worker_id || `${w.gpu_name}-${w.gpu_id}`;
        if (!chartHistory.power) chartHistory.power = {};
        chartHistory.power[key] = Number(w.power_watts || w.gpu_utilization * 5 || 0);
      });

      // GPU temperature (use worker_id for unique key)
      workersData.forEach((w) => {
        const key = w.worker_id || `${w.gpu_name}-${w.gpu_id}`;
        if (!chartHistory.temp) chartHistory.temp = {};
        chartHistory.temp[key] = Number(w.temperature || 0);
      });

      chartHistory.labels.push(timeLabel);
      chartHistory.latency.push(avgLatency);
      chartHistory.requests.push(deltaRequests);

      // Keep only recent history
      if (chartHistory.labels.length > MAX_HISTORY) {
        chartHistory.labels.shift();
        chartHistory.latency.shift();
        chartHistory.requests.shift();
      }

      updateCharts();
    }

    function _keysChanged(oldKeys, newKeys) {
      return !oldKeys || oldKeys.length !== newKeys.length || oldKeys.some((k, i) => k !== newKeys[i]);
    }

    function updateCharts() {
      const anim = { duration: 300 };
      const chartBase = (overrides = {}) => ({ responsive: true, maintainAspectRatio: false, animation: anim, ...overrides });
      const noLegend = { legend: { display: false } };
      const scalesY = {
        y: { display: true, grid: { color: 'rgba(150, 210, 255, 0.1)' }, ticks: { color: '#9fb6c8', font: { size: 10 } } },
        x: { display: false }
      };
      const scalesXY = {
        y: { display: true, grid: { color: 'rgba(150, 210, 255, 0.1)' }, ticks: { color: '#9fb6c8' } },
        x: { display: true, grid: { color: 'rgba(150, 210, 255, 0.1)' }, ticks: { color: '#9fb6c8' } }
      };

      // --- Latency chart (line) ---
      const latCtx = document.getElementById('latency-chart');
      if (latCtx) {
        if (!latencyChart) {
          latencyChart = new Chart(latCtx, {
            type: 'line',
            data: { labels: [], datasets: [{ label: 'Latency (ms)', data: [], borderColor: '#5eead4', backgroundColor: 'rgba(94, 234, 212, 0.1)', fill: true, tension: 0.3, pointRadius: 2 }] },
            options: chartBase({ plugins: noLegend, scales: scalesY })
          });
        }
        latencyChart.data.labels = chartHistory.labels;
        latencyChart.data.datasets[0].data = chartHistory.latency;
        latencyChart.update();
      }

      // --- Requests chart (bar) ---
      const reqCtx = document.getElementById('requests-chart');
      if (reqCtx) {
        if (!requestsChart) {
          requestsChart = new Chart(reqCtx, {
            type: 'bar',
            data: { labels: [], datasets: [{ label: 'Requests', data: [], backgroundColor: 'rgba(96, 165, 250, 0.7)' }] },
            options: chartBase({ plugins: noLegend, scales: scalesY })
          });
        }
        requestsChart.data.labels = chartHistory.labels;
        requestsChart.data.datasets[0].data = chartHistory.requests;
        requestsChart.update();
      }

      // --- GPU utilization chart (line, dynamic datasets) ---
      const gpuCtx = document.getElementById('gpu-chart');
      if (gpuCtx) {
        const gpuKeys = Object.keys(chartHistory.gpu);
        if (gpuChart && gpuKeys.length > 0 && !_keysChanged(gpuChart._keys, gpuKeys)) {
          gpuKeys.forEach((key, idx) => { gpuChart.data.datasets[idx].data = chartHistory.gpu[key]; });
          gpuChart.update();
        } else if (gpuKeys.length > 0) {
          if (gpuChart) gpuChart.destroy();
          const gpuColors = ['#5eead4', '#60a5fa', '#f59e0b', '#f87171', '#34d399'];
          gpuChart = new Chart(gpuCtx, {
            type: 'line',
            data: { labels: chartHistory.labels, datasets: gpuKeys.map((key, idx) => ({ label: key, data: chartHistory.gpu[key], borderColor: gpuColors[idx % gpuColors.length], backgroundColor: 'transparent', tension: 0.3, pointRadius: 2 })) },
            options: chartBase({ plugins: { legend: { display: true, position: 'bottom', labels: { color: '#9fb6c8', boxWidth: 12, padding: 8 } } }, scales: { x: { display: false }, y: { display: true, min: 0, max: 100, grid: { color: 'rgba(150, 210, 255, 0.1)' }, ticks: { color: '#9fb6c8', font: { size: 10 }, callback: v => v + '%' } } } })
          });
          gpuChart._keys = gpuKeys;
        }
      }

      // --- Model usage chart (doughnut, dynamic) ---
      const modelCtx = document.getElementById('model-chart');
      if (modelCtx) {
        const modelKeys = Object.keys(chartHistory.model);
        if (modelChart && modelKeys.length > 0 && !_keysChanged(modelChart._keys, modelKeys)) {
          modelChart.data.datasets[0].data = modelKeys.map(k => chartHistory.model[k]);
          modelChart.update();
        } else if (modelKeys.length > 0) {
          if (modelChart) modelChart.destroy();
          const modelColors = ['#5eead4', '#60a5fa', '#f59e0b', '#f87171', '#34d399', '#a78bfa'];
          modelChart = new Chart(modelCtx, {
            type: 'doughnut',
            data: { labels: modelKeys, datasets: [{ data: modelKeys.map(k => chartHistory.model[k]), backgroundColor: modelColors.slice(0, modelKeys.length) }] },
            options: chartBase({ plugins: { legend: { display: true, position: 'bottom', labels: { color: '#9fb6c8', boxWidth: 12, padding: 8 } } } })
          });
          modelChart._keys = modelKeys;
        }
      }

      // --- Worker load chart (horizontal bar, dynamic) ---
      const workerCtx = document.getElementById('worker-chart');
      if (workerCtx) {
        const workerKeys = Object.keys(chartHistory.workerLoad);
        if (workerChart && workerKeys.length > 0 && !_keysChanged(workerChart._keys, workerKeys)) {
          workerChart.data.datasets[0].data = workerKeys.map(k => chartHistory.workerLoad[k]);
          workerChart.update();
        } else if (workerKeys.length > 0) {
          if (workerChart) workerChart.destroy();
          workerChart = new Chart(workerCtx, {
            type: 'bar',
            data: { labels: workerKeys, datasets: [{ label: 'Queue', data: workerKeys.map(k => chartHistory.workerLoad[k]), backgroundColor: 'rgba(96, 165, 250, 0.7)' }] },
            options: chartBase({ indexAxis: 'y', plugins: noLegend, scales: { x: { display: true, grid: { color: 'rgba(150, 210, 255, 0.1)' }, ticks: { color: '#9fb6c8' } }, y: { display: true, grid: { color: 'rgba(150, 210, 255, 0.1)' }, ticks: { color: '#9fb6c8', font: { size: 10 } } } } })
          });
          workerChart._keys = workerKeys;
        }
      }

      // --- Latency distribution chart (bar, fixed 4 categories) ---
      const latDistCtx = document.getElementById('latency-dist-chart');
      if (latDistCtx) {
        const dist = chartHistory.latencyDist;
        if (dist) {
          const labels = ['Avg', 'P50', 'P95', 'P99'];
          const values = [dist.avg || 0, dist.p50 || 0, dist.p95 || 0, dist.p99 || 0];
          if (!latencyDistChart) {
            latencyDistChart = new Chart(latDistCtx, {
              type: 'bar',
              data: { labels: labels, datasets: [{ label: 'Latency (ms)', data: values, backgroundColor: ['#60a5fa', '#5eead4', '#f59e0b', '#f87171'] }] },
              options: chartBase({ plugins: noLegend, scales: { y: { display: true, grid: { color: 'rgba(150, 210, 255, 0.1)' }, ticks: { color: '#9fb6c8', callback: v => v + 'ms' } }, x: { display: true, grid: { color: 'rgba(150, 210, 255, 0.1)' }, ticks: { color: '#9fb6c8' } } } })
            });
          } else {
            latencyDistChart.data.datasets[0].data = values;
            latencyDistChart.update();
          }
        }
      }

      // --- Tokens per second chart (doughnut, fixed 2 items) ---
      const tokensCtx = document.getElementById('tokens-chart');
      if (tokensCtx && chartHistory.tokensPerSec !== undefined) {
        if (!tokensChart) {
          tokensChart = new Chart(tokensCtx, {
            type: 'doughnut',
            data: { labels: ['Tokens/sec', 'Idle'], datasets: [{ data: [chartHistory.tokensPerSec, Math.max(0, 2000 - chartHistory.tokensPerSec)], backgroundColor: ['#5eead4', 'rgba(94, 234, 212, 0.2)'] }] },
            options: chartBase({ plugins: noLegend })
          });
        } else {
          tokensChart.data.datasets[0].data = [chartHistory.tokensPerSec, Math.max(0, 2000 - chartHistory.tokensPerSec)];
          tokensChart.update();
        }
      }

      // --- Time to first token chart (changes type: bar with data, doughnut idle) ---
      const ttftCtx = document.getElementById('ttft-chart');
      if (ttftCtx) {
        if (chartHistory.ttft > 0) {
          const ttftColor = chartHistory.ttft < 500 ? '#34d399' : chartHistory.ttft < 1000 ? '#5eead4' : chartHistory.ttft < 2000 ? '#f59e0b' : '#f87171';
          if (ttftChart && ttftChart.config.type !== 'bar') { ttftChart.destroy(); ttftChart = null; }
          if (!ttftChart) {
            ttftChart = new Chart(ttftCtx, {
              type: 'bar',
              data: { labels: ['TTFT'], datasets: [{ data: [chartHistory.ttft], backgroundColor: [ttftColor] }] },
              options: chartBase({ indexAxis: 'y', plugins: { legend: { display: false }, title: { display: true, text: chartHistory.ttft.toFixed(0) + 'ms', color: ttftColor } }, scales: { x: { display: true, min: 0, max: Math.max(5000, chartHistory.ttft * 1.2), grid: { color: 'rgba(150, 210, 255, 0.1)' }, ticks: { color: '#9fb6c8' } }, y: { display: false } } })
            });
          } else {
            ttftChart.data.datasets[0].data = [chartHistory.ttft];
            ttftChart.data.datasets[0].backgroundColor = [ttftColor];
            ttftChart.options.plugins.title.text = chartHistory.ttft.toFixed(0) + 'ms';
            ttftChart.options.plugins.title.color = ttftColor;
            ttftChart.options.scales.x.max = Math.max(5000, chartHistory.ttft * 1.2);
            ttftChart.update();
          }
        } else if (ttftCtx) {
          if (ttftChart && ttftChart.config.type !== 'doughnut') { ttftChart.destroy(); ttftChart = null; }
          if (!ttftChart) {
            ttftChart = new Chart(ttftCtx, {
              type: 'doughnut',
              data: { labels: ['Idle'], datasets: [{ data: [1], backgroundColor: ['rgba(150, 210, 255, 0.2)'] }] },
              options: chartBase({ plugins: noLegend })
            });
          }
        }
      }

      // --- GPU Memory chart (bar, dynamic) ---
      const memCtx = document.getElementById('memory-chart');
      if (memCtx && chartHistory.memory) {
        const memKeys = Object.keys(chartHistory.memory);
        const memValues = memKeys.map(k => chartHistory.memory[k]);
        if (memoryChart && !_keysChanged(memoryChart._keys, memKeys)) {
          memoryChart.data.datasets[0].data = memValues;
          memoryChart.data.datasets[0].backgroundColor = memValues.map(v => v > 20000 ? '#f87171' : v > 15000 ? '#f59e0b' : '#5eead4');
          memoryChart.update();
        } else if (memKeys.length > 0) {
          if (memoryChart) memoryChart.destroy();
          memoryChart = new Chart(memCtx, {
            type: 'bar',
            data: { labels: memKeys, datasets: [{ label: 'Memory (MB)', data: memValues, backgroundColor: memValues.map(v => v > 20000 ? '#f87171' : v > 15000 ? '#f59e0b' : '#5eead4') }] },
            options: chartBase({ plugins: noLegend, scales: scalesXY })
          });
          memoryChart._keys = memKeys;
        }
      }

      // --- Power Draw chart (bar, dynamic) ---
      const powCtx = document.getElementById('power-chart');
      if (powCtx && chartHistory.power) {
        const powKeys = Object.keys(chartHistory.power);
        const powValues = powKeys.map(k => chartHistory.power[k]);
        if (powerChart && !_keysChanged(powerChart._keys, powKeys)) {
          powerChart.data.datasets[0].data = powValues;
          powerChart.data.datasets[0].backgroundColor = powValues.map(v => v > 300 ? '#f87171' : v > 200 ? '#f59e0b' : '#60a5fa');
          powerChart.update();
        } else if (powKeys.length > 0) {
          if (powerChart) powerChart.destroy();
          powerChart = new Chart(powCtx, {
            type: 'bar',
            data: { labels: powKeys, datasets: [{ label: 'Power (W)', data: powValues, backgroundColor: powValues.map(v => v > 300 ? '#f87171' : v > 200 ? '#f59e0b' : '#60a5fa') }] },
            options: chartBase({ plugins: noLegend, scales: scalesXY })
          });
          powerChart._keys = powKeys;
        }
      }

      // --- Temperature chart (bar, dynamic) ---
      const tempCtx = document.getElementById('temp-chart');
      if (tempCtx && chartHistory.temp) {
        const tempKeys = Object.keys(chartHistory.temp);
        const tempValues = tempKeys.map(k => chartHistory.temp[k]);
        if (tempChart && !_keysChanged(tempChart._keys, tempKeys)) {
          tempChart.data.datasets[0].data = tempValues;
          tempChart.data.datasets[0].backgroundColor = tempValues.map(v => v > 85 ? '#f87171' : v > 75 ? '#f59e0b' : '#34d399');
          tempChart.update();
        } else if (tempKeys.length > 0) {
          if (tempChart) tempChart.destroy();
          tempChart = new Chart(tempCtx, {
            type: 'bar',
            data: { labels: tempKeys, datasets: [{ label: 'Temp (C)', data: tempValues, backgroundColor: tempValues.map(v => v > 85 ? '#f87171' : v > 75 ? '#f59e0b' : '#34d399') }] },
            options: chartBase({ plugins: noLegend, scales: { y: { display: true, max: 100, grid: { color: 'rgba(150, 210, 255, 0.1)' }, ticks: { color: '#9fb6c8' } }, x: { display: true, grid: { color: 'rgba(150, 210, 255, 0.1)' }, ticks: { color: '#9fb6c8' } } } })
          });
          tempChart._keys = tempKeys;
        }
      }

      // --- Error rate chart (doughnut, fixed 2 items) ---
      const errCtx = document.getElementById('error-chart');
      if (errCtx && chartHistory.errorRate !== undefined) {
        const errColor = chartHistory.errorRate < 1 ? '#34d399' : chartHistory.errorRate < 5 ? '#f59e0b' : '#f87171';
        if (!errorChart) {
          errorChart = new Chart(errCtx, {
            type: 'doughnut',
            data: { labels: ['Success', 'Errors'], datasets: [{ data: [Math.max(0, 100 - chartHistory.errorRate), chartHistory.errorRate], backgroundColor: ['#34d399', errColor] }] },
            options: chartBase({ plugins: { legend: { display: false }, title: { display: true, text: chartHistory.errorRate.toFixed(1) + '%', color: errColor } } })
          });
        } else {
          errorChart.data.datasets[0].data = [Math.max(0, 100 - chartHistory.errorRate), chartHistory.errorRate];
          errorChart.data.datasets[0].backgroundColor = ['#34d399', errColor];
          errorChart.options.plugins.title.text = chartHistory.errorRate.toFixed(1) + '%';
          errorChart.options.plugins.title.color = errColor;
          errorChart.update();
        }
      }

      setChartGroup(activeChartGroup);
    }

    function redirectLogin() {
      window.location.href = '/login';
    }

    async function refresh() {
      const response = await fetch('/api/overview');
      if (response.status === 401) { redirectLogin(); return; }
      if (!response.ok) {
        let message = `Overview API returned ${response.status}`;
        try {
          const errorData = await response.json();
          message = errorData.detail || message;
        } catch(e) {}
        throw new Error(message);
      }
      renderOverview(await response.json());
      renderTraces();
    }

    async function renderTraces() {
      const panel = document.getElementById('traces-panel');
      if (!panel) return;
      try {
        const response = await fetch('/api/traces');
        if (response.status === 401) { redirectLogin(); return; }
        if (!response.ok) {
          panel.innerHTML = `<span class="muted">Traces source unavailable (${response.status})</span>`;
          return;
        }
        const data = await response.json();
        if (data.error) {
          panel.innerHTML = `<span class="muted">Traces unavailable: ${escapeHtml(data.error)}</span>`;
          return;
        }
        const spans = data.spans || [];
        const traces = data.execution_traces || [];
        let html = `<div class="mono muted">${spans.length} spans · ${(data.trace_ids || []).length} traces · ${traces.length} execution traces</div>`;
        if (spans.length) {
          html += '<div class="table-wrap"><table><thead><tr><th>Name</th><th>Trace</th><th>Span</th><th>Parent</th><th>Elapsed (ms)</th><th>Attributes</th></tr></thead><tbody>';
          const rows = spans.slice(-200);
          for (const span of rows) {
            const attrs = Object.entries(span.attributes || {}).slice(0, 3).map(([k, v]) => `${k}=${v}`).join(' ');
            html += `<tr><td>${escapeHtml(span.name || '')}</td><td class="mono">${escapeHtml((span.trace_id || '').slice(0, 12))}</td><td class="mono">${escapeHtml((span.span_id || '').slice(0, 12))}</td><td class="mono">${escapeHtml((span.parent_span_id || '—').slice(0, 12))}</td><td>${span.elapsed_ms == null ? '—' : span.elapsed_ms.toFixed(2)}</td><td class="muted">${escapeHtml(attrs)}</td></tr>`;
          }
          html += '</tbody></table></div>';
        } else {
          html += '<span class="muted">No spans recorded yet.</span>';
        }
        if (traces.length) {
          html += '<div class="table-wrap"><table style="margin-top:12px"><thead><tr><th>Execution</th><th>Duration (ms)</th><th>Spans</th></tr></thead><tbody>';
          for (const trace of traces.slice(-50)) {
            html += `<tr><td class="mono">${escapeHtml(trace.execution_id || '')}</td><td>${(trace.total_duration_ms || 0).toFixed(1)}</td><td>${trace.span_count || 0}</td></tr>`;
          }
          html += '</tbody></table></div>';
        }
        panel.innerHTML = html;
      } catch (error) {
        panel.innerHTML = `<span class="muted">Traces unavailable: ${escapeHtml(summarizeError(error))}</span>`;
      }
    }

    async function toggleProvider(event, provider, enable) {
      const endpoint = enable ? `/api/providers/${encodeURIComponent(provider)}/enable` : `/api/providers/${encodeURIComponent(provider)}/disable`;
      const restoreButton = setButtonBusy(event?.currentTarget, enable ? 'Enabling...' : 'Disabling...');
      setOperationStatus(`${enable ? 'Enabling' : 'Disabling'} ${provider}...`, 'warn');
      try {
        await mutateDashboard(endpoint, { method: 'POST' });
        setOperationStatus(`${provider} ${enable ? 'enabled' : 'disabled'}.`, 'ok');
        await refresh();
      } catch (error) {
        setOperationStatus(`Failed to ${enable ? 'enable' : 'disable'} ${provider}: ${summarizeError(error)}`, 'bad');
      } finally {
        restoreButton();
      }
    }

    async function probeProvider(event, provider) {
      const restoreButton = setButtonBusy(event?.currentTarget, 'Probing...');
      setOperationStatus(`Probing ${provider} health...`, 'warn');
      try {
        const result = await mutateDashboard(`/api/providers/${encodeURIComponent(provider)}/probe`, { method: 'POST' });
        if (!result.ok) {
          const message = result.result?.message || result.result?.status || 'Probe failed.';
          throw new Error(message);
        }
        setOperationStatus(`${provider} probe passed.`, 'ok');
        await refresh();
      } catch (error) {
        setOperationStatus(`${provider} probe failed: ${summarizeError(error)}`, 'bad');
      } finally {
        restoreButton();
      }
    }

    async function setLocalOnlyMode(event, enabled) {
      const endpoint = enabled ? '/api/routing/local-only/enable' : '/api/routing/local-only/disable';
      const restoreButton = setButtonBusy(event?.currentTarget, enabled ? 'Pausing cloud...' : 'Enabling all...');
      setOperationStatus(enabled ? 'Switching to local only mode...' : 'Enabling all routing providers...', 'warn');
      try {
        await mutateDashboard(endpoint, { method: 'POST' });
        setOperationStatus(enabled ? 'Local only mode enabled.' : 'All routing providers enabled.', 'ok');
        await refresh();
      } catch (error) {
        setOperationStatus(`Failed to update routing mode: ${summarizeError(error)}`, 'bad');
      } finally {
        restoreButton();
      }
    }

    async function addOverride(event) {
      const modelEl = document.getElementById('override-model');
      const providerEl = document.getElementById('override-provider');
      if (!modelEl || !providerEl) return;
      const model = modelEl.value.trim();
      const provider = providerEl.value;
      if (!model) {
        setOperationStatus('Enter a model name before adding an override.', 'bad');
        return;
      }
      const restoreButton = setButtonBusy(event?.currentTarget || document.getElementById('add-override-button'), 'Adding...');
      setOperationStatus(`Setting ${model} to route through ${provider}...`, 'warn');
      try {
        await mutateDashboard('/api/routing/overrides', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ model, provider }),
        });
        const omEl = document.getElementById('override-model');
        if (omEl) omEl.value = '';
        setOperationStatus(`${model} now routes through ${provider}.`, 'ok');
        await refresh();
      } catch (error) {
        setOperationStatus(`Failed to set override for ${model}: ${summarizeError(error)}`, 'bad');
      } finally {
        restoreButton();
      }
    }

    async function removeOverride(event, model) {
      const restoreButton = setButtonBusy(event?.currentTarget, 'Removing...');
      setOperationStatus(`Removing override for ${model}...`, 'warn');
      try {
        await mutateDashboard(`/api/routing/overrides/${encodeURIComponent(model)}`, { method: 'DELETE' });
        setOperationStatus(`Override removed for ${model}.`, 'ok');
        await refresh();
      } catch (error) {
        setOperationStatus(`Failed to remove override for ${model}: ${summarizeError(error)}`, 'bad');
      } finally {
        restoreButton();
      }
    }

    function renderCredentials(cloudList) {
      const section = document.getElementById('credential-section');
      if (!section) return;

      const grid = document.getElementById('credential-grid');
      if (!grid) return;

      // inject missing credential cards for custom providers
      for (const cp of cloudList) {
        if (document.getElementById(`cred-card-${cp.name}`)) continue;
        if (!cp.is_custom) continue;
        const card = document.createElement('div');
        card.className = 'provider-card';
        card.id = `cred-card-${cp.name}`;
        card.innerHTML = `
          <div class="provider-top">
            <div>
              <div class="provider-name">${cp.name}</div>
              <div class="provider-sub" id="cred-sub-${cp.name}">${cp.ok ? 'Connected' : (cp.status || 'Not configured')}</div>
            </div>
          </div>
          <div id="cred-keys-${cp.name}" style="font-size:0.85rem;color:var(--muted);padding:6px 0;">Loading credentials...</div>
          <div style="display:flex;gap:6px;margin-top:8px;padding-top:8px;border-top:1px solid var(--line);">
            <input id="cred-key-${cp.name}" class="control-input" type="password" placeholder="API key" style="flex:1;min-width:0;font-size:0.8rem;">
            <input id="cred-label-${cp.name}" class="control-input" type="text" placeholder="Label" style="width:100px;font-size:0.8rem;">
            <button class="btn btn-primary" style="white-space:nowrap;" onclick="addCredential(event,'${cp.name}')">Add</button>
          </div>`;
        grid.appendChild(card);
      }

      // remove stale credential cards for deleted custom providers
      const customNames = new Set(cloudList.filter(c => c.is_custom).map(c => c.name));
      for (const card of grid.querySelectorAll('.provider-card')) {
        const name = card.id.replace('cred-card-', '');
        if (customNames.has(name)) continue;
        if (['nvidia_nim', 'openai', 'gemini', 'ollama_cloud'].includes(name)) continue;
        card.remove();
      }

      const cards = grid.querySelectorAll('.provider-card');
      for (const card of cards) {
        const name = card.id.replace('cred-card-', '');
        const cloud = cloudList.find(c => c.name === name);
        const sub = document.getElementById(`cred-sub-${name}`);
        if (sub) sub.textContent = (cloud && cloud.ok) ? 'Connected' : (cloud ? cloud.status : 'Not configured');
      }

      loadCredentialKeys();
    }

    async function loadCredentialKeys() {
      const cards = document.querySelectorAll('#credential-grid .provider-card');
      for (const card of cards) {
        const name = card.id.replace('cred-card-', '');
        let creds, statuses;
        try {
          const resp = await fetch(`/api/credentials/${name}`);
          creds = resp.ok ? await resp.json() : [];
          const sResp = await fetch(`/api/credentials/${name}/status`);
          statuses = sResp.ok ? await sResp.json() : [];
        } catch (e) {
          creds = [];
          statuses = [];
        }

        const statusMap = {};
        for (const s of statuses) { statusMap[s.api_key] = s; }

        let html;
        if (creds.length === 0) {
          html = '<div style="color:var(--muted);padding:6px 0;">No credentials configured.</div>';
        } else {
          html = creds.map((c, i) => {
            const st = statusMap[c.api_key.slice(0, 8) + '...'] || {};
            const cooldownHtml = st.on_cooldown
              ? `<span class="bad" style="font-size:0.75rem;">cooldown ${st.cooldown_remaining_s}s</span>`
              : `<span class="ok" style="font-size:0.75rem;">active</span>`;
            return `<div style="display:flex;align-items:center;gap:8px;padding:6px 0;border-bottom:1px solid var(--line);font-size:0.85rem;">
              <span style="flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${c.label || c.api_key.slice(0, 12) + '...'}</span>
              ${cooldownHtml}
              <button class="btn btn-danger" style="padding:3px 8px;" onclick="removeCredential(event,'${name}',${i})">Remove</button>
            </div>`;
          }).join('');
        }
        const el = document.getElementById(`cred-keys-${name}`);
        if (el) el.innerHTML = html;
      }
    }

    async function addCredential(event, provider) {
      console.log('addCredential called', provider, event);
      const keyEl = document.getElementById(`cred-key-${provider}`);
      const labelEl = document.getElementById(`cred-label-${provider}`);
      if (!keyEl || !keyEl.value.trim()) {
        setOperationStatus('API key is required.', 'bad');
        return;
      }
      const restoreButton = setButtonBusy(event?.currentTarget, 'Adding...');
      setOperationStatus(`Adding credential for ${provider}...`, 'warn');
      try {
        const existingResp = await fetch(`/api/credentials/${provider}`);
        const existing = existingResp.ok ? await existingResp.json() : [];
        existing.push({
          api_key: keyEl.value.trim(),
          label: (labelEl?.value || '').trim(),
          base_url: '',
          cooldown_s: null,
        });
        await mutateDashboard(`/api/credentials/${provider}`, {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(existing),
        });
        keyEl.value = '';
        if (labelEl) labelEl.value = '';
        setOperationStatus(`Credential added for ${provider}.`, 'ok');
        await refresh();
      } catch (error) {
        setOperationStatus(`Failed to add credential: ${summarizeError(error)}`, 'bad');
      } finally {
        restoreButton();
      }
    }

    async function removeCredential(event, provider, index) {
      const restoreButton = setButtonBusy(event?.currentTarget, 'Removing...');
      setOperationStatus(`Removing credential ${index} from ${provider}...`, 'warn');
      try {
        const existingResp = await fetch(`/api/credentials/${provider}`);
        const existing = existingResp.ok ? await existingResp.json() : [];
        existing.splice(index, 1);
        await mutateDashboard(`/api/credentials/${provider}`, {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(existing),
        });
        setOperationStatus(`Credential removed from ${provider}.`, 'ok');
        await refresh();
      } catch (error) {
        setOperationStatus(`Failed to remove credential: ${summarizeError(error)}`, 'bad');
      } finally {
        restoreButton();
      }
    }

    setChartGroup(activeChartGroup);
    refresh().catch(renderDashboardError);

    // SSE with exponential backoff
    let sseRetryDelay = 1000;
    const SSE_MAX_DELAY = 30000;
    let sseTimer = null;

    function connectSSE() {
      const es = new EventSource('/api/events');
      es.onmessage = (event) => {
        sseRetryDelay = 1000; // reset on successful message
        try {
          renderOverview(JSON.parse(event.data));
        } catch(e) {
          renderDashboardError(e);
        }
      };
      es.onerror = () => {
        es.close();
        if (sseTimer) clearTimeout(sseTimer);
        sseTimer = setTimeout(connectSSE, sseRetryDelay);
        sseRetryDelay = Math.min(sseRetryDelay * 2, SSE_MAX_DELAY);
      };
    }
    connectSSE();

    // ── Custom Providers ──────────────────────────────────────────────

    function renderCustomProviders(data) {
      const grid = document.getElementById('custom-provider-grid');
      if (!grid) return;
      const providers = data.custom_providers || [];
      if (!providers.length) {
        grid.innerHTML = '<div style="color:var(--muted);padding:12px;">No custom providers configured.</div>';
        return;
      }
      grid.innerHTML = providers.map(p => `
        <div class="provider-card" id="cp-card-${escapeJsString(p.name)}">
          <div class="provider-top">
            <div>
              <div class="provider-name">${escapeHtml(p.name)}</div>
              <div class="provider-sub">${escapeHtml(p.base_url)}</div>
            </div>
            <span class="pill ${statusClass(p.configured ? 'ok' : 'bad')}">${p.configured ? 'configured' : 'no key'}</span>
          </div>
          <div class="provider-actions" style="display:flex;gap:6px;margin-top:8px;padding-top:8px;border-top:1px solid var(--line);">
            <button class="btn btn-primary" onclick="probeCustomProvider('${escapeJsString(p.name)}')">Test</button>
            <button class="btn" onclick="editCustomProvider('${escapeJsString(p.name)}')">Edit</button>
            <button class="btn btn-danger" onclick="deleteCustomProvider('${escapeJsString(p.name)}')">Delete</button>
            <span id="cp-probe-${escapeJsString(p.name)}" style="font-size:0.8rem;color:var(--muted);align-self:center;"></span>
          </div>
        </div>
      `).join('');
    }

    async function addCustomProvider(event) {
      const btn = event.currentTarget;
      const restore = setButtonBusy(btn, 'Adding...');
      try {
        const name = document.getElementById('cp-name').value.trim();
        const baseUrl = document.getElementById('cp-baseurl').value.trim();
        const apiKey = document.getElementById('cp-apikey').value.trim();
        if (!name || !baseUrl || !apiKey) {
          setOperationStatus('All fields are required.', 'bad');
          return;
        }
        await mutateDashboard('/api/custom-providers', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ name, base_url: baseUrl, api_key: apiKey }),
        });
        document.getElementById('cp-name').value = '';
        document.getElementById('cp-baseurl').value = '';
        document.getElementById('cp-apikey').value = '';
        await refresh();
        setOperationStatus(`Provider "${name}" added.`, 'ok');
      } catch (err) {
        setOperationStatus(`Failed: ${err.message}`, 'bad');
      } finally {
        restore();
      }
    }

    async function probeCustomProvider(name) {
      const span = document.getElementById(`cp-probe-${name}`);
      if (span) span.textContent = 'Probing...';
      try {
        const result = await mutateDashboard(`/api/custom-providers/${encodeURIComponent(name)}/probe`, { method: 'POST' });
        if (span) span.textContent = result.ok
          ? `OK (${result.latency_ms || '?'}ms, ${result.model_count || 0} models)`
          : `Failed: ${result.status}`;
      } catch (err) {
        if (span) span.textContent = `Error: ${err.message}`;
      }
    }

    async function deleteCustomProvider(name) {
      if (!confirm(`Delete provider "${name}"?`)) return;
      try {
        await mutateDashboard(`/api/custom-providers/${encodeURIComponent(name)}`, { method: 'DELETE' });
        await refresh();
        setOperationStatus(`Provider "${name}" deleted.`, 'ok');
      } catch (err) {
        setOperationStatus(`Failed: ${err.message}`, 'bad');
      }
    }

    function editCustomProvider(name) {
      const container = document.getElementById('custom-provider-section');
      const nameInput = document.getElementById('cp-name');
      const baseUrlInput = document.getElementById('cp-baseurl');
      const apiKeyInput = document.getElementById('cp-apikey');
      const addBtn = container.querySelector('.btn-primary');
      nameInput.value = name;
      nameInput.readOnly = true;
      addBtn.textContent = 'Save';
      addBtn.onclick = async function saveEdit(event) {
        const restore = setButtonBusy(addBtn, 'Saving...');
        try {
          const baseUrl = baseUrlInput.value.trim();
          const apiKey = apiKeyInput.value.trim();
          const body = {};
          if (baseUrl) body.base_url = baseUrl;
          if (apiKey) body.api_key = apiKey;
          await mutateDashboard(`/api/custom-providers/${encodeURIComponent(name)}`, {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body),
          });
          nameInput.readOnly = false;
          nameInput.value = '';
          baseUrlInput.value = '';
          apiKeyInput.value = '';
          addBtn.textContent = 'Add';
          addBtn.onclick = addCustomProvider;
          await refresh();
          setOperationStatus(`Provider "${name}" updated.`, 'ok');
        } catch (err) {
          setOperationStatus(`Failed: ${err.message}`, 'bad');
        } finally {
          restore();
        }
      };
    }

    let _notifConfig = null;

    function _escAttr(value) {
      return String(value ?? '').replace(/&/g, '&amp;').replace(/"/g, '&quot;')
        .replace(/</g, '&lt;').replace(/>/g, '&gt;');
    }

    async function loadNotificationSettings() {
      const panel = document.getElementById('notifications-panel');
      if (!panel) return;
      try {
        _notifConfig = await mutateDashboard('/api/notifications');
        renderNotificationsPanel(panel);
      } catch (err) {
        panel.innerHTML = `<span class="muted">Failed to load: ${_escAttr(err.message)}</span>`;
      }
    }

    async function loadServiceControl() {
      const panel = document.getElementById('svc-panel');
      if (!panel) return;
      try {
        const data = await mutateDashboard('/api/services');
        const rows = (data.services || []).map((s) => `
          <label style="display:flex;align-items:center;gap:8px;padding:6px 12px;border:1px solid var(--border,#ddd);border-radius:6px;font-size:0.9rem;">
            <input type="checkbox" ${s.enabled ? 'checked' : ''} onchange="toggleLauncherService('${s.name}', this)">
            <span class="mono">${s.name}</span>
            <span style="color:var(--muted);font-size:0.8rem;">port ${s.port ?? '-'}</span>
            <span id="svc-state-${s.name}" style="margin-left:auto;font-size:0.8rem;${s.enabled ? 'color:#22c55e;' : 'color:#94a3b8;'}">${s.enabled ? '● enabled' : '○ disabled'}</span>
          </label>`).join('');
        panel.innerHTML = `
          <div style="font-size:0.8rem;color:var(--muted);margin-bottom:10px;">
            取消勾選 → launcher 會在數秒內停止該服務，watchdog 同時停止監控（不再告警）；重新勾選 → 自動啟動並恢復監控。
          </div>
          <div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:10px;">${rows}</div>`;
      } catch (err) {
        panel.innerHTML = `<span class="muted">Failed to load: ${_escAttr(err.message)}</span>`;
      }
    }

    async function toggleLauncherService(name, checkbox) {
      const stateEl = document.getElementById(`svc-state-${name}`);
      const enabled = checkbox.checked;
      if (stateEl) { stateEl.textContent = '…saving'; stateEl.style.color = 'var(--muted)'; }
      try {
        await mutateDashboard(`/api/services/${name}`, {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ enabled }),
        });
        if (stateEl) {
          stateEl.textContent = enabled ? '● enabled' : '○ disabled';
          stateEl.style.color = enabled ? '#22c55e' : '#94a3b8';
        }
        setOperationStatus(`${name} ${enabled ? 'enabled' : 'disabled'} — launcher will reconcile shortly.`, 'ok');
      } catch (err) {
        checkbox.checked = !enabled;
        if (stateEl) { stateEl.textContent = enabled ? '○ disabled' : '● enabled'; stateEl.style.color = enabled ? '#94a3b8' : '#22c55e'; }
        setOperationStatus(`Failed: ${err.message}`, 'bad');
      }
    }

    function _sevSelect(id, current) {
      const opts = ['info', 'warning', 'critical'].map((s) =>
        `<option value="${s}" ${s === current ? 'selected' : ''}>${s}</option>`).join('');
      return `<select id="${id}" style="padding:4px;">${opts}</select>`;
    }

    function renderNotificationsPanel(panel) {
      const cfg = _notifConfig || {};
      const ch = cfg.channels || {};
      const tg = ch.telegram || {};
      const sc = ch.synology_chat || {};
      const wd = cfg.watchdog || {};
      const rules = wd.rules || {};
      const rss = rules.service_rss_mb || {};
      const disk = rules.disk_free_pct || {};
      const ar = wd.auto_restart || {};
      const allServices = ['control_plane', 'openai_router', 'anthropic_router', 'dashboard', 'metrics', 'node_agent', 'worker_agent', 'task_worker'];
      const excludedSet = new Set(wd.exclude_services || []);

      panel.innerHTML = `
        <div style="display:flex;gap:24px;flex-wrap:wrap;">
          <div style="flex:1;min-width:280px;">
            <h4 style="margin:0 0 8px;">Telegram</h4>
            <label style="display:block;font-size:0.85rem;margin-bottom:6px;">
              <input type="checkbox" id="ntf-tg-enabled" ${tg.enabled ? 'checked' : ''}> Enabled
              ${tg.has_bot_token
                ? `<span style="color:#22c55e;font-weight:600;margin-left:6px;">● 已設定</span><span class="mono" style="color:var(--muted);margin-left:6px;">${_escAttr(tg.bot_token_hint || '')}</span>`
                : '<span style="color:#94a3b8;margin-left:6px;">○ 未設定</span>'}
            </label>
            <div style="font-size:0.85rem;margin-bottom:4px;">Bot Token</div>
            <input type="password" id="ntf-tg-token"
                   placeholder="${tg.has_bot_token ? `已儲存 ${tg.bot_token_hint || ''} — 留空保持不變，輸入新值可覆蓋` : '貼上 Bot Token（格式：123456:ABC-DEF...）'}"
                   style="width:100%;margin-bottom:2px;padding:5px;${tg.has_bot_token ? 'border-color:#22c55e;' : ''}">
            ${tg.has_bot_token ? '<div style="font-size:0.75rem;color:#22c55e;margin-bottom:4px;">✓ 已安全儲存於 config/notifications.json</div>' : '<div style="height:18px;"></div>'}
            <div style="font-size:0.85rem;margin-bottom:4px;">Chat ID</div>
            <input type="text" id="ntf-tg-chatid" value="${_escAttr(tg.chat_id || '')}" placeholder="-1001234567890 or 12345678"
                   style="width:100%;margin-bottom:6px;padding:5px;">
            <div style="font-size:0.85rem;margin-bottom:4px;">Min severity</div>
            ${_sevSelect('ntf-tg-sev', tg.min_severity || 'warning')}
            <button class="btn" style="margin-top:10px;padding:5px 12px;" onclick="testNotificationChannel('telegram', this)">Send test message</button>
          </div>

          <div style="flex:1;min-width:280px;">
            <h4 style="margin:0 0 8px;">Synology Chat</h4>
            <label style="display:block;font-size:0.85rem;margin-bottom:6px;">
              <input type="checkbox" id="ntf-sc-enabled" ${sc.enabled ? 'checked' : ''}> Enabled
              ${sc.has_webhook_url
                ? `<span style="color:#22c55e;font-weight:600;margin-left:6px;">● 已設定</span><span class="mono" style="color:var(--muted);margin-left:6px;">${_escAttr(sc.webhook_url_hint || '')}</span>`
                : '<span style="color:#94a3b8;margin-left:6px;">○ 未設定</span>'}
            </label>
            <div style="font-size:0.85rem;margin-bottom:4px;">Incoming Webhook URL</div>
            <input type="text" id="ntf-sc-webhook"
                   placeholder="${sc.has_webhook_url ? `已儲存 ${sc.webhook_url_hint || ''} — 留空保持不變，輸入新值可覆蓋` : 'https://nas:5001/webapi/entry.cgi?api=SYNO.Chat.External...'}"
                   style="width:100%;margin-bottom:2px;padding:5px;${sc.has_webhook_url ? 'border-color:#22c55e;' : ''}">
            ${sc.has_webhook_url ? '<div style="font-size:0.75rem;color:#22c55e;margin-bottom:4px;">✓ 已安全儲存於 config/notifications.json</div>' : '<div style="height:18px;"></div>'}
            <div style="font-size:0.85rem;margin-bottom:4px;">Min severity</div>
            ${_sevSelect('ntf-sc-sev', sc.min_severity || 'warning')}
            <button class="btn" style="margin-top:10px;padding:5px 12px;" onclick="testNotificationChannel('synology_chat', this)">Send test message</button>
          </div>

          <div style="flex:1.4;min-width:320px;">
            <h4 style="margin:0 0 8px;">Watchdog</h4>
            <label style="display:block;font-size:0.85rem;margin-bottom:6px;">
              <input type="checkbox" id="ntf-wd-enabled" ${wd.enabled !== false ? 'checked' : ''}> Watchdog enabled
            </label>
            <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;font-size:0.85rem;">
              <label>Interval (s)<input type="number" id="ntf-wd-interval" value="${wd.interval_s || 30}" min="5" style="width:100%;padding:4px;"></label>
              <label>Health timeout (s)<input type="number" id="ntf-wd-timeout" value="${wd.health_timeout_s || 10}" min="1" style="width:100%;padding:4px;"></label>
              <label>Hang failures to alert<input type="number" id="ntf-wd-hangfail" value="${wd.hang_failures_to_alert || 3}" min="1" style="width:100%;padding:4px;"></label>
              <label>Startup grace (s)<input type="number" id="ntf-wd-grace" value="${wd.startup_grace_s ?? 180}" min="0" style="width:100%;padding:4px;" title="剛啟動的服務在此秒數內不會觸發無回應告警"></label>
              <label>RSS warn / critical (MB)
                <div style="display:flex;gap:4px;">
                  <input type="number" id="ntf-rss-warn" value="${rss.warn || 4096}" style="width:100%;padding:4px;">
                  <input type="number" id="ntf-rss-crit" value="${rss.critical || ''}" placeholder="critical" style="width:100%;padding:4px;">
                </div>
              </label>
              <label>Disk free warn % / critical %
                <div style="display:flex;gap:4px;">
                  <input type="number" id="ntf-disk-warn" value="${disk.warn ?? 15}" step="0.5" style="width:100%;padding:4px;">
                  <input type="number" id="ntf-disk-crit" value="${disk.critical ?? 5}" step="0.5" style="width:100%;padding:4px;">
                </div>
              </label>
            </div>
            <h4 style="margin:12px 0 8px;">Auto-restart</h4>
            <label style="display:block;font-size:0.85rem;margin-bottom:6px;">
              <input type="checkbox" id="ntf-ar-enabled" ${ar.enabled ? 'checked' : ''}> Enable auto-restart on dead/unresponsive services
            </label>
            <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:6px;font-size:0.85rem;">
              <label>Restart after (s)<input type="number" id="ntf-ar-after" value="${ar.restart_after_s ?? 60}" min="0" style="width:100%;padding:4px;"></label>
              <label>Cooldown (s)<input type="number" id="ntf-ar-cooldown" value="${ar.cooldown_s ?? 1800}" min="0" style="width:100%;padding:4px;"></label>
              <label>Max / day<input type="number" id="ntf-ar-maxday" value="${ar.max_per_day ?? 4}" min="0" style="width:100%;padding:4px;"></label>
            </div>
            <div style="font-size:0.85rem;margin:6px 0 4px;">Exclude from auto-restart (comma-separated)</div>
            <input type="text" id="ntf-ar-exclude" value="${_escAttr((ar.exclude || []).join(', '))}" placeholder="task_worker" style="width:100%;padding:4px;">
            <h4 style="margin:12px 0 8px;">Monitored services</h4>
            <div style="font-size:0.75rem;color:var(--muted);margin-bottom:6px;">取消勾選 = 完全不監控、不告警、不重啟</div>
            <div style="display:flex;flex-wrap:wrap;gap:4px 14px;font-size:0.85rem;">
              ${allServices.map((s) => `<label><input type="checkbox" class="ntf-wd-svc" value="${s}" ${excludedSet.has(s) ? '' : 'checked'}> ${s}</label>`).join('')}
            </div>
          </div>
        </div>
        <div style="margin-top:14px;display:flex;align-items:center;gap:12px;">
          <button class="btn btn-primary" style="padding:6px 18px;" onclick="saveNotificationSettings(this)">Save settings</button>
          <span id="ntf-save-status" class="mono" style="color:var(--muted);"></span>
        </div>`;
    }

    async function saveNotificationSettings(button) {
      if (!_notifConfig) return;
      const restore = setButtonBusy(button, 'Saving...');
      const statusEl = document.getElementById('ntf-save-status');
      try {
        const val = (id) => document.getElementById(id)?.value;
        const num = (id, fallback = null) => {
          const raw = val(id);
          return raw === '' || raw === undefined ? fallback : Number(raw);
        };
        const wdOld = _notifConfig.watchdog || {};
        const body = {
          channels: {
            telegram: {
              enabled: document.getElementById('ntf-tg-enabled')?.checked || false,
              bot_token: val('ntf-tg-token')?.trim() || '',
              chat_id: val('ntf-tg-chatid')?.trim() || '',
              min_severity: val('ntf-tg-sev') || 'warning',
            },
            synology_chat: {
              enabled: document.getElementById('ntf-sc-enabled')?.checked || false,
              webhook_url: val('ntf-sc-webhook')?.trim() || '',
              min_severity: val('ntf-sc-sev') || 'warning',
            },
          },
          watchdog: {
            ...wdOld,
            enabled: document.getElementById('ntf-wd-enabled')?.checked || false,
            interval_s: Math.max(5, num('ntf-wd-interval', 30)),
            health_timeout_s: Math.max(1, num('ntf-wd-timeout', 10)),
            hang_failures_to_alert: Math.max(1, num('ntf-wd-hangfail', 3)),
            startup_grace_s: Math.max(0, num('ntf-wd-grace', 180)),
            exclude_services: Array.from(document.querySelectorAll('.ntf-wd-svc')).filter((el) => !el.checked).map((el) => el.value),
            rules: {
              ...((wdOld.rules || {})),
              service_rss_mb: {
                warn: num('ntf-rss-warn', 4096),
                ...(num('ntf-rss-crit') ? { critical: num('ntf-rss-crit') } : {}),
              },
              disk_free_pct: { warn: num('ntf-disk-warn', 15), critical: num('ntf-disk-crit', 5) },
            },
            auto_restart: {
              enabled: document.getElementById('ntf-ar-enabled')?.checked || false,
              restart_after_s: Math.max(0, num('ntf-ar-after', 60)),
              cooldown_s: Math.max(0, num('ntf-ar-cooldown', 1800)),
              max_per_day: Math.max(0, num('ntf-ar-maxday', 4)),
              exclude: (val('ntf-ar-exclude') || '').split(',').map((s) => s.trim()).filter(Boolean),
            },
          },
        };
        await mutateDashboard('/api/notifications', {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
        });
        if (statusEl) statusEl.textContent = 'Saved.';
        setOperationStatus('Notification settings saved.', 'ok');
        await loadNotificationSettings();
      } catch (err) {
        if (statusEl) statusEl.textContent = `Failed: ${err.message}`;
        setOperationStatus(`Failed: ${err.message}`, 'bad');
      } finally {
        restore();
      }
    }

    async function testNotificationChannel(channel, button) {
      const restore = setButtonBusy(button, 'Sending...');
      try {
        const result = await mutateDashboard(`/api/notifications/test/${channel}`, { method: 'POST' });
        setOperationStatus(`Test message sent via ${channel}.`, 'ok');
      } catch (err) {
        setOperationStatus(`Test failed (${channel}): ${err.message}`, 'bad');
      } finally {
        restore();
      }
    }

    let mmModels = [];
    let mmProviders = { local: [], cloud: [] };
    let mmCapabilities = [];
    let mmEditingName = null;
    let mmEditingProvider = null;

    function encodeModelName(name) {
      return encodeURIComponent(name).replace(/%2F/gi, '/');
    }

    function setModelStatus(message, level = 'ok') {
      const el = document.getElementById('mm-status');
      if (!el) return;
      el.textContent = message;
      el.style.color = level === 'bad' ? '#e66' : '';
    }

    document.addEventListener('keydown', (e) => {
      if (e.key !== 'Escape') return;
      const drawer = document.getElementById('mm-drawer');
      if (drawer && drawer.style.display !== 'none') closeModelDrawer();
    });

    async function loadModels() {
      const resp = await fetch('/api/models');
      const data = await resp.json();
      mmModels = data.models || [];
      const providerSel = document.getElementById('mm-provider-filter');
      if (providerSel && providerSel.options.length <= 1) {
        const names = [...new Set(mmModels.map(m => m.provider))].sort();
        providerSel.innerHTML = '<option value="">All providers</option>' +
          names.map(p => `<option value="${escapeHtml(p)}">${escapeHtml(p)}</option>`).join('');
      }
      if (!mmCapabilities.length) {
        try {
          mmCapabilities = (await (await fetch('/api/models/capabilities')).json()).capabilities || [];
        } catch (e) {}
      }
      const capSel = document.getElementById('mm-capability-filter');
      if (capSel && capSel.options.length <= 1) {
        capSel.innerHTML = '<option value="">All capabilities</option>' +
          mmCapabilities.map(c => `<option value="${c.value}">${escapeHtml(c.label)}</option>`).join('');
      }
      renderModelsTable();
    }

    async function loadModelMeta() {
      try {
        mmProviders = await (await fetch('/api/models/providers')).json();
        mmCapabilities = (await (await fetch('/api/models/capabilities')).json()).capabilities || [];
      } catch (e) {}
    }

    async function openModelDrawer(name = null, provider = null, preset = null) {
      await loadModelMeta();
      mmEditingName = name;
      mmEditingProvider = provider;
      const model = preset || mmModels.find(m => m.name === name && (!provider || m.provider === provider)) || { capabilities: [], context_length: null, max_output_tokens: null };
      document.getElementById('mm-drawer-title').textContent = name ? `Edit: ${name}` : 'New Model';
      document.getElementById('mm-name').value = model.name || '';
      document.getElementById('mm-category').value = model.category || 'local';
      document.getElementById('mm-context').value = model.context_length ?? '';
      document.getElementById('mm-max-output').value = model.max_output_tokens ?? '';
      document.getElementById('mm-provider-fallbacks').value = (model.provider_fallbacks || []).join(', ');
      document.getElementById('mm-errors').textContent = '';
      renderModelProviderOptions(model.provider);
      renderModelCapabilities(model.capabilities || []);
      renderModelBindings(model.worker_bindings || []);
      toggleModelCategory();
      document.getElementById('mm-drawer').style.display = 'block';
      document.getElementById('mm-backdrop').style.display = 'block';
    }

    function closeModelDrawer() {
      document.getElementById('mm-drawer').style.display = 'none';
      const backdrop = document.getElementById('mm-backdrop');
      if (backdrop) backdrop.style.display = 'none';
      mmEditingName = null;
    }

    function toggleModelCategory() {
      const local = document.getElementById('mm-category').value === 'local';
      document.getElementById('mm-bindings').style.display = local ? 'block' : 'none';
      renderModelProviderOptions(document.getElementById('mm-provider').value);
    }

    function renderModelProviderOptions(selected) {
      const category = document.getElementById('mm-category').value;
      const list = mmProviders[category] || [];
      document.getElementById('mm-provider').innerHTML = list
        .map(p => `<option value="${escapeHtml(p)}" ${p === selected ? 'selected' : ''}>${escapeHtml(p)}</option>`).join('');
    }

    function renderModelCapabilities(selected) {
      const groups = ['core', 'reasoning', 'modality', 'other'];
      document.getElementById('mm-capabilities').innerHTML = groups.map(g => `
        <div><strong>${g}</strong><br>${mmCapabilities.filter(c => c.group === g).map(c =>
          `<label style="margin-right:8px;"><input type="checkbox" value="${c.value}" ${selected.includes(c.value) ? 'checked' : ''}> ${escapeHtml(c.label)}</label>`).join('')}</div>`).join('');
    }

    function renderModelBindings(bindings) {
      document.getElementById('mm-bindings').innerHTML =
        `<div><strong>Worker bindings</strong></div>` +
        bindings.map((b, i) => `<div><input data-mm-node="${i}" value="${escapeHtml(b.node_id || '')}"><input type="number" data-mm-port="${i}" value="${b.port || ''}"></div>`).join('') +
        `<button class="btn" onclick="addModelBinding()">＋ Binding</button>`;
    }

    function addModelBinding() {
      const container = document.getElementById('mm-bindings');
      const index = container.querySelectorAll('[data-mm-node]').length;
      container.insertAdjacentHTML('beforeend', `<div><input data-mm-node="${index}"><input type="number" data-mm-port="${index}"></div>`);
    }

    function collectModelPayload() {
      const category = document.getElementById('mm-category').value;
      const pfbRaw = document.getElementById('mm-provider-fallbacks').value.trim();
      const payload = {
        name: document.getElementById('mm-name').value.trim(),
        provider: document.getElementById('mm-provider').value,
        capabilities: Array.from(document.querySelectorAll('#mm-capabilities input:checked')).map(i => i.value),
        context_length: document.getElementById('mm-context').value ? Number(document.getElementById('mm-context').value) : null,
        max_output_tokens: document.getElementById('mm-max-output').value ? Number(document.getElementById('mm-max-output').value) : null,
        provider_fallbacks: pfbRaw ? pfbRaw.split(',').map(s => s.trim()).filter(Boolean) : undefined,
      };
      if (category === 'local') {
        const nodes = document.querySelectorAll('[data-mm-node]');
        const ports = document.querySelectorAll('[data-mm-port]');
        payload.worker_bindings = Array.from(nodes).map((n, i) => ({ node_id: n.value.trim(), port: Number(ports[i].value) }));
      } else {
        payload.worker_ports = [];
      }
      return payload;
    }

    async function saveModel() {
      const payload = collectModelPayload();
      const errorsEl = document.getElementById('mm-errors');
      errorsEl.textContent = '';
      try {
        if (mmEditingName) {
          const providerQ = mmEditingProvider ? `?provider=${encodeURIComponent(mmEditingProvider)}` : '';
          const url = `/api/models/${encodeModelName(mmEditingName)}${providerQ}`;
          let resp = await fetch(url, {
            method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
          if (resp.status === 409) {
            const detail = (await resp.json()).detail || {};
            if (Array.isArray(detail.references)) {
              if (confirm(`"${mmEditingName}" is referenced by ${detail.references.length} setting(s). Update them too?`)) {
                resp = await fetch(`${url}?update_references=true`, {
                  method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
              } else if (confirm('Rename the model without updating those references?')) {
                resp = await fetch(`${url}?rename_only=true`, {
                  method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
              } else {
                return;
              }
            }
          }
          if (!resp.ok) {
            const err = await resp.json().catch(() => ({}));
            throw new Error(JSON.stringify(err.detail || err));
          }
        } else {
          const resp = await fetch('/api/models', {
            method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
          if (!resp.ok) {
            const err = await resp.json().catch(() => ({}));
            throw new Error(JSON.stringify(err.detail || err));
          }
        }
        closeModelDrawer();
        await loadModels();
      } catch (err) {
        errorsEl.textContent = err.message;
      }
    }

    async function fetchModelContext() {
      const name = document.getElementById('mm-name').value.trim();
      if (!name) return;
      try {
        const resp = await fetch(`/api/models/${encodeModelName(name)}/fetch-context`, { method: 'POST' });
        if (resp.ok) {
          document.getElementById('mm-context').value = (await resp.json()).context_length;
        } else {
          document.getElementById('mm-errors').textContent = 'Auto-fetch failed';
        }
      } catch (err) {
        document.getElementById('mm-errors').textContent = `Auto-fetch failed: ${err.message}`;
      }
    }

    function renderModelsTable() {
      const search = (document.getElementById('mm-search')?.value || '').toLowerCase();
      const provider = document.getElementById('mm-provider-filter')?.value || '';
      const category = document.getElementById('mm-category-filter')?.value || '';
      const capability = document.getElementById('mm-capability-filter')?.value || '';
      const rows = mmModels.filter(m =>
        (!search || (m.name || '').toLowerCase().includes(search)) &&
        (!provider || m.provider === provider) &&
        (!category || m.category === category) &&
        (!capability || (m.capabilities || []).includes(capability)));
      document.getElementById('mm-table').innerHTML = rows.map(m => `
        <tr>
          <td>${escapeHtml(m.name)}</td>
          <td>${m.category}</td>
          <td>${escapeHtml(m.provider)}</td>
          <td>${(m.capabilities || []).map(c => `<span class="badge">${escapeHtml(c)}</span>`).join(' ')}</td>
          <td>${m.context_length ?? '—'}</td>
          <td>${m.max_output_tokens ?? '—'}</td>
          <td>${escapeHtml((m.workers || []).join(', ')) || '—'}</td>
          <td>
            <button class="btn" onclick="openModelDrawer('${escapeHtml(m.name)}','${escapeHtml(m.provider)}')">Edit</button>
            <button class="btn" onclick="duplicateModel('${escapeHtml(m.name)}','${escapeHtml(m.provider)}')">Copy</button>
            <button class="btn danger" onclick="deleteModel('${escapeHtml(m.name)}','${escapeHtml(m.provider)}')">Delete</button>
          </td>
        </tr>`).join('') || '<tr><td colspan="8">No models.</td></tr>';
      document.getElementById('mm-summary').textContent =
        `Total ${mmModels.length} · Local ${mmModels.filter(m => m.category === 'local').length} · Cloud ${mmModels.filter(m => m.category === 'cloud').length} · loaded ${new Date().toLocaleTimeString()}`;
    }

    async function reloadModels(button) {
      const restore = button ? setButtonBusy(button, 'Reloading…') : () => {};
      const before = JSON.stringify(mmModels);
      try {
        const result = await mutateDashboard('/api/models/reload', { method: 'POST' });
        await loadModels();
        const changed = JSON.stringify(mmModels) !== before;
        const count = (result && result.count) ?? mmModels.length;
        setModelStatus(
          changed ? `Reloaded — ${count} models (changes detected)` : `Reloaded — no changes (${count} models)`,
          'ok'
        );
      } catch (err) {
        setModelStatus(`Reload failed: ${err.message}`, 'bad');
      } finally {
        restore();
      }
    }

    async function deleteModel(name, provider = null) {
      const label = provider ? `${name} (${provider})` : name;
      if (!confirm(`Delete ${label}?`)) return;
      try {
        const url = provider
          ? `/api/models/${encodeModelName(name)}?provider=${encodeURIComponent(provider)}`
          : `/api/models/${encodeModelName(name)}`;
        await mutateDashboard(url, { method: 'DELETE' });
        await loadModels();
      } catch (err) {
        setModelStatus(`Delete failed: ${err.message}`, 'bad');
      }
    }

    function duplicateModel(name, provider = null) {
      const src = mmModels.find(m => m.name === name && (!provider || m.provider === provider));
      if (src) openModelDrawer(null, null, { ...src, name: `${name}-copy` });
    }

    let wsPanelInitialized = false;
    let wsConfig = { order: [], providers: [] };

    async function renderWebSearchPanel() {
      const el = document.getElementById('web-search-providers');
      if (!el) return;
      try {
        const data = await (await fetch('/api/web-search/config')).json();
        wsConfig = { order: data.order || [], providers: data.providers || [] };
      } catch (e) {
        el.textContent = 'Failed to load web search config';
        return;
      }
      el.innerHTML = '<span class="subsection-title" style="font-size:0.85rem;">Web Search — priority order</span>' +
        '<div id="ws-rows"></div>' +
        '<div style="margin-top:6px;"><button class="btn primary" onclick="saveWebSearchOrder()">Save</button> ' +
        '<span id="ws-status" class="muted"></span></div>';
      renderWebSearchRows();
    }

    function renderWebSearchRows() {
      const rowsEl = document.getElementById('ws-rows');
      if (!rowsEl) return;
      const configured = Object.fromEntries((wsConfig.providers || []).map(p => [p.name, p.configured]));
      rowsEl.innerHTML = (wsConfig.order || []).map((name, i) => `
        <div style="display:flex; gap:6px; align-items:center; margin-top:4px;">
          <span class="pill"><strong>${escapeHtml(name)}</strong><span class="${configured[name] ? 'ok' : 'warn'}">${configured[name] ? 'configured' : 'not set'}</span></span>
          <button class="btn" onclick="moveWebSearch(${i}, -1)">↑</button>
          <button class="btn" onclick="moveWebSearch(${i}, 1)">↓</button>
        </div>`).join('') || '<span class="muted">no providers</span>';
    }

    function moveWebSearch(index, delta) {
      const target = index + delta;
      if (target < 0 || target >= wsConfig.order.length) return;
      const arr = wsConfig.order;
      const tmp = arr[index];
      arr[index] = arr[target];
      arr[target] = tmp;
      renderWebSearchRows();
    }

    async function saveWebSearchOrder() {
      try {
        await mutateDashboard('/api/web-search/config', {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ order: wsConfig.order }),
        });
        await renderWebSearchPanel();
        const statusEl = document.getElementById('ws-status');
        if (statusEl) statusEl.textContent = 'Saved';
      } catch (err) {
        const statusEl = document.getElementById('ws-status');
        if (statusEl) statusEl.textContent = `Failed: ${err.message}`;
      }
    }

    async function loadFallbackModelOptions() {
      const select = document.getElementById('fallback-model-select');
      if (!select) return;
      let data = {};
      try {
        data = await mutateDashboard('/api/model-fallbacks/options');
      } catch (err) {
        return;
      }
      const options = data.options || [];
      select.innerHTML = options.map(option => {
        const disabled = option.chat_capable ? '' : ' disabled';
        const suffix = option.chat_capable ? '' : ' — non-chat';
        return `<option value="${option.value}" data-provider="${option.provider}"${disabled}>${option.label}${suffix}</option>`;
      }).join('');
      const qualified = data.current_provider ? `${data.current_provider}/${data.current}` : '';
      const values = [...select.options].map(option => option.value);
      if (values.includes(qualified)) {
        select.value = qualified;
      } else if (values.includes(data.current)) {
        select.value = data.current;
      }
    }

    async function saveDefaultFallbackModel(event) {
      const select = document.getElementById('fallback-model-select');
      const button = document.getElementById('fallback-model-save');
      const statusEl = document.getElementById('fallback-model-status');
      if (!select || !select.value) return;
      const done = setButtonBusy(button, 'Saving...');
      if (statusEl) statusEl.textContent = '';
      try {
        const provider = select.options[select.selectedIndex]?.dataset?.provider || '';
        const result = await mutateDashboard('/api/model-fallbacks', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ model: select.value, provider }),
        });
        if (statusEl) statusEl.textContent = `Saved: ${result.model || select.value}`;
        await loadFallbackModelOptions();
        await refresh();
      } catch (err) {
        if (statusEl) statusEl.textContent = `Failed: ${err.message}`;
      } finally {
        done();
      }
    }

    if (document.getElementById('notifications-panel')) {
      loadNotificationSettings().catch(() => {});
      loadServiceControl().catch(() => {});
      loadFallbackModelOptions().catch(() => {});
    }
