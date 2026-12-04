T      = readtable('<FIGURES_DIR>/ki67_supplemental/ki67_nuclear_GT_vs_pred.csv');
gt     = T.ki67_GT;
pred   = T.ki67_pred;

Thr    = readtable('<FIGURES_DIR>/ki67_supplemental/ki67_nuclear_thresholds.csv');
thresh_gt   = Thr.thresh_GT;
thresh_pred = Thr.thresh_pred;

r = corr(gt, pred, 'Type', 'Pearson');

figure('Position', [100, 100, 600, 600]);
scatter(gt, pred, 100, 'filled', ...
    'MarkerFaceColor', [0 0 0], ...
    'MarkerFaceAlpha', 1);
hold on;

% y=x identity line
mn = min([gt; pred]);
mx = max([gt; pred]);
h = plot([mn mx], [mn mx], 'r--', 'LineWidth', 1.2);
h.Color(4) = 0.5;

% GT threshold — horizontal line (y axis)
yline(thresh_gt,   '-',  ...
    'Color', [0 0.85 0.85], 'LineWidth', 1.5, 'LabelHorizontalAlignment', 'left');

% Pred threshold — vertical line (x axis)
xline(thresh_pred, '-', ...
    'Color', [0 0 1],      'LineWidth', 1.5, 'LabelVerticalAlignment',   'bottom');

xlabel('GT mean Ki67 nucleus intensity',   'FontSize', 12);
ylabel('Pred mean Ki67 nucleus intensity', 'FontSize', 12);
title(sprintf('Pearson r = %.2f (n=%d)', r, numel(gt)), 'FontSize', 14);
grid on;
legend({'Data', 'y=x', 'GT threshold', 'Pred threshold'}, 'Location', 'northwest');
xlim([0 255])
ylim([0 255])

set(gcf, 'Renderer', 'painters');
if ~exist('svgs','dir'), mkdir('svgs'); end
% saveas(gcf, 'svgs/ki67_nuclear_scatterplot.svg');