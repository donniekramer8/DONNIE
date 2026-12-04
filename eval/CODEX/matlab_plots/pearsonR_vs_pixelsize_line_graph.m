%% Load data
csv_path = '<FIGURES_DIR>/codex_figure4/pearson_r_vs_pixel_size.csv';
T = readtable(csv_path, 'VariableNamingRule','preserve');

pixel_sizes = T{:,1};
marker_names = T.Properties.VariableNames(2:end-1);
Y = T{:, 2:end-1};
Y_mean = T{:, end};

n_channels = size(Y,2);

%% Figure setup
figure('Units','inches','Position',[1 1 10 6],'Color','w');
hold on;

set(gca, ...
    'FontName','Helvetica', ...
    'FontSize',12, ...
    'LineWidth',2.5, ...
    'TickLength',[0.015 0.015], ...
    'XScale','log');

%% Colors
colors = lines(n_channels);

%% Plot lines and store handles
h_lines = gobjects(n_channels+1,1);

for i = 1:n_channels
    h_lines(i) = plot(pixel_sizes, Y(:,i), '-', ...
        'Color', colors(i,:), ...
        'LineWidth', 2.5);
end

% Mean line (thick, on top)
h_lines(end) = plot(pixel_sizes, Y_mean, 'o-', ...
    'Color','k', ...
    'LineWidth',4.5, ...
    'MarkerSize',8.5, ...
    'MarkerFaceColor','w');

%% Axis formatting
ylim([0 1]);

xlabel('Window Size (pixels)', 'FontSize',14,'FontWeight','bold');
ylabel('Pearson Correlation (r)', 'FontSize',14,'FontWeight','bold');

set(gca, ...
    'XTick', pixel_sizes, ...
    'XTickLabel', string(pixel_sizes), ...
    'FontSize',11);

%% Grid (subtle)
%grid on;
%set(gca, 'GridAlpha',0.2, 'GridLineStyle','-');

%% Legend
legend_labels = [marker_names, {'Mean'}];

lgd = legend(h_lines, legend_labels, ...
    'Location','northeastoutside', ...
    'FontSize',10);

lgd.Box = 'on';
lgd.Color = 'white';
lgd.ItemTokenSize = [20 12];

%% Spine cleanup
box off;
ax = gca;
ax.LineWidth = 2.5;

%% Tight layout
set(gca,'LooseInset',get(gca,'TightInset'));

hold off;

% saveas(gcf, 'svgs/pearsonR_pixel_size.svg');