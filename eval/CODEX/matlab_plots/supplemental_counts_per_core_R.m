% ── Load data ────────────────────────────────────────────────────────────────
pth = '<FIGURES_DIR>/codex_figure3/skin_scatter_data_3_23_26.csv';
T = readtable(pth);   % columns: marker, file_name, n_positive_GT, n_positive_pred
markers = unique(T.marker, 'stable');
n_markers = numel(markers);

% ── Layout ───────────────────────────────────────────────────────────────────
n_cols = 5;
n_rows = ceil(n_markers / n_cols);

fig = figure('Units','inches','Position',[0 0 n_cols*4, n_rows*4]);
tiledlayout(n_rows, n_cols, 'TileSpacing','compact','Padding','compact');

for idx = 2:n_markers
    marker = markers{idx};
    sub  = T(strcmp(T.marker, marker), :);
    gt   = sub.n_positive_GT;
    pred = sub.n_positive_pred;

    nexttile;

    % Scatter — filled black markers
    scatter(gt, pred, 40, 'filled', 'MarkerFaceColor', 'black');
    hold on;

    % Pearson r
    if numel(gt) >= 2
        r = corr(gt, pred, 'Type', 'Pearson');
        r_str = sprintf('Pearson r: %.3f', r);
    else
        r_str = 'Pearson r: NA';
    end

    xlabel('GT Positives',   'FontSize', 14);
    ylabel('Pred Positives', 'FontSize', 14);
    title({marker; r_str},   'FontSize', 10);

    grid on;

    % y=x identity line — drawn AFTER scatter so limits are set by data
    xLimits = xlim;
    h = plot(xLimits, xLimits, 'r--', 'LineWidth', 1.5);
    h.Color(4) = 0.7;

    % Nice round ticks: 3 ticks from 0 to max
    ax_max = max([xlim ylim]);
    tick_step = round(ax_max / 2 / 100) * 100;   % round to nearest 100
    if tick_step == 0, tick_step = ceil(ax_max / 2); end
    xticks(0 : tick_step : ax_max);
    yticks(0 : tick_step : ax_max);
end

set(gcf, 'Renderer', 'painters');

% ── Save as SVG ──────────────────────────────────────────────────────────────
if ~exist('svgs','dir'), mkdir('svgs'); end
filename = 'svgs/sox10_counts_scatterplot.svg';
% saveas(gcf, filename);