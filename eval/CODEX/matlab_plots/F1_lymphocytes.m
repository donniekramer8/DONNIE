% data copy pasted / generated from here: eval/CODEX/figure3_f1_scores.ipynb


% Data Preparation
% Rows: CD3e, CD20, CD3e OR CD20
% Columns: F1, Sensitivity, Specificity
%                    f1  sensitivity  specificity
%CD3e OR CD20  0.845368     0.880777     0.895462
%CD3e          0.631021     0.641545     0.892053
%CD20          0.600420     0.677264     0.863415

data = [0.845368, 0.880777, 0.895462
        0.631021, 0.641545, 0.892053;
        0.600420, 0.677264, 0.863415];

labels = {'CD3e OR CD20', 'CD3e', 'CD20'};

% Create the figure
figure('Color', 'w', 'Position', [100, 100, 1000, 600]);
b = bar(data, 'EdgeColor', 'k', 'LineWidth', 1.5);

% Apply the same colors from the Python plot
b(1).FaceColor = [52, 152, 219]/255;  % Blue (F1 Score)
b(2).FaceColor = [230, 126, 34]/255;  % Orange (Sensitivity)
b(3).FaceColor = [46, 204, 113]/255;  % Green (Specificity)

% Adjust Axes and Fonts
ax = gca;
ax.XTickLabel = labels;
ax.FontSize = 18;
ax.FontWeight = 'bold';
ax.YLim = [0 1.1]; % Extra room for text labels
ax.XAxis.LineWidth = 1.5;
ax.YAxis.LineWidth = 1.5;

% Labels and Title
ylabel('Score', 'FontSize', 22, 'FontWeight', 'bold');
title('Marker Performance Comparison', 'FontSize', 26, 'FontWeight', 'bold');

% Remove gridlines (guidelines)
grid off;

% Add Legend
lgd = legend({'F1 Score', 'Sensitivity', 'Specificity'}, ...
    'Location', 'northeastoutside', 'FontSize', 16);

% Add text labels on top of bars
for i = 1:numel(b)
    xData = b(i).XEndPoints;
    yData = b(i).YEndPoints;
    text(xData, yData, string(num2str(yData', '%.2f')), ...
        'HorizontalAlignment', 'center', ...
        'VerticalAlignment', 'bottom', ...
        'FontSize', 14, ...
        'FontWeight', 'bold');
end

% Standardize the layout
set(gcf, 'Units', 'Normalized', 'OuterPosition', [0 0 1 1]);

filename = 'svgs/lymphocyte_F1.svg';
% saveas(gcf, filename);