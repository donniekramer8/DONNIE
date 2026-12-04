% data made from: eval/CODEX/figure3_f1_scores.ipynb
pth_csv = '<OUTPUT_DIR>/f1_scores_cell_type_subsets.csv';

tab = readtable(pth_csv);

% Rename cols
tab.Properties.VariableNames = {'Marker', 'F1 Score', 'Sensitivity', 'Specificity', 'AUC', 'Accuracy', 'Balanced Accuracy'};
% Rename rows
%tab.Properties.RowNames = {'SOX10'}...

labels = tab.Marker; 
% Extract only F1, Sensitivity, and Specificity columns
plotData = [tab.("F1 Score"), tab.AUC, tab.("Balanced Accuracy")];

% 2. Create the Figure
figure('Color', 'w', 'Position', [100, 100, 1000, 600]);
b = bar(plotData, 'EdgeColor', 'k', 'LineWidth', 1.5);

% Apply the colors
b(1).FaceColor = [52, 152, 219]/255;  % Blue (F1 Score)
b(2).FaceColor = [230, 126, 34]/255;  % Orange (Sensitivity)
b(3).FaceColor = [46, 204, 113]/255;  % Green (Specificity)

% 3. Adjust Axes and Fonts
ax = gca;
ax.XTickLabel = labels;
ax.XTick = 1:numel(labels); % Ensures every marker has a tick
ax.FontSize = 18;
ax.FontWeight = 'bold';
ax.YLim = [0 1]; % Slightly higher to prevent text clipping
ax.XAxis.LineWidth = 1.5;
ax.YAxis.LineWidth = 1.5;

% Labels and Title
ylabel('Score', 'FontSize', 22, 'FontWeight', 'bold');
title('Marker Performance Comparison', 'FontSize', 26, 'FontWeight', 'bold');
grid off;

% 4. Add Legend
lgd = legend({'F1 Score', 'AUC', 'Balanced Accuracy'}, ...
    'Location', 'northeastoutside', 'FontSize', 16);

% 5. Add text labels on top of bars
% for i = 1:numel(b)
%     xData = b(i).XEndPoints;
%     yData = b(i).YEndPoints;
%     % Using row vectors for text placement
%     text(xData, yData, string(num2str(yData', '%.2f')), ...
%         'HorizontalAlignment', 'center', ...
%         'VerticalAlignment', 'bottom', ...
%         'FontSize', 12, ... % Slightly smaller to avoid overlap with more bars
%         'FontWeight', 'bold');
% end

% 6. Standardize and Save
set(gcf, 'Units', 'Normalized', 'OuterPosition', [0 0 1 1]);
% saveas(gcf, 'svgs/panel_E_statistics.svg');