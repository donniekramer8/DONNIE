T = readtable('<FIGURES_DIR>/codex_figure3/cell_type_proportions_GT_vs_pred.csv', 'VariableNamingRule', 'preserve');
gt        = T.("Ground Truth");
pred      = T.("Predicted");
cellTypes = T.("cell_type");

colorMap = containers.Map( ...
    {0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14}, ...
    {[76 146 195]/255, [190 210 236]/255, [255 152  62]/255, [255 200 147]/255, ...
     [86 179  86]/255, [172 229 161]/255, [222  82  83]/255, [255 172 171]/255, ...
     [169 133 202]/255, [208 191 221]/255, [163 120 111]/255, [207 176 169]/255, ...
     [232 146 206]/255, [248 196 219]/255, [152 152 152]/255} ...
);

r = corr(gt, pred, 'Type', 'Pearson');

figure('Position', [100, 100, 600, 600]);
hold on;

for i = 1:numel(cellTypes)
    ct  = cellTypes(i);
    rgb = colorMap(ct);
    scatter(gt(i), pred(i), 120, 'filled', ...
        'MarkerFaceColor', rgb, ...
        'MarkerEdgeColor', 'black', ...
        'MarkerFaceAlpha', 0.8);
end

max_val = max([gt; pred]) * 1.1;
plot([0 max_val], [0 max_val], 'r--', 'LineWidth', 1.5, 'DisplayName', 'Ideal Fit (y=x)');

title(sprintf('Cell Type Proportion Fidelity Pearson R = %.2f', r), 'FontSize', 14);
xlabel('Ground Truth Proportion',  'FontSize', 12);
ylabel('Predicted Proportion',    'FontSize', 12);
grid on;
xlim([0 max_val]);
ylim([0 max_val]);

set(gcf, 'Renderer', 'painters');


set(gcf,'position',[100 100 1000 333]);

if ~exist('svgs','dir'), mkdir('svgs'); end
% saveas(gcf, 'svgs/cell_type_proportions_scatterplot.svg');