pth_csv = '<FIGURES_DIR>/codex_figure4/cluster_proportions.csv';
T = readtable(pth_csv, 'VariableNamingRule','preserve');

cluster_order = [8, 10, 6, 7, 4, 0, 13, 5, 12, 9, 3, 14, 2, 1, 11];

% Reorder table rows to match cluster_order
[~, idx] = ismember(cluster_order, T.("Cluster"));
T_ord = T(idx, :);

% Create a bar plot for Ground Truth
figure('Units', 'inches', 'Position', [1, 1, 10, 4]); 
bar(T_ord.("Ground Truth"));
ylabel('Proportion of Total Cells');
title('Ground Truth Proportions');
xlabel('Clusters');

set(gca, ...
    'XTick', 1:numel(cluster_order), ...
    'XTickLabel', string(cluster_order));

grid on;
ylim([0 0.4]);
saveas(gcf, 'svgs/GT_cluster_proportions_bar_graph.svg');

% Create a bar plot for Predicted
figure('Units', 'inches', 'Position', [1, 1, 10, 4]);
bar(T_ord.Predicted);
ylabel('Proportion of Total Cells');
title('Predicted Proportions');
xlabel('Clusters');

set(gca, ...
    'XTick', 1:numel(cluster_order), ...
    'XTickLabel', string(cluster_order));

grid on;
ylim([0 0.4]);
saveas(gcf, 'svgs/pred_cluster_proportions_bar_graph.svg');
