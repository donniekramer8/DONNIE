% Paths
pth_corr = '<FIGURES_DIR>/codex_figure3/pearsonR_skin_vs_TMA.csv';
pth_int  = '<FIGURES_DIR>/codex_figure3/skin_barplot_cellular_mean_intensity_pearson_r.csv';

% Read data
corrTbl = readtable(pth_corr);      % columns: Marker | PearsonR_pixel | PearsonR_cell
intTbl  = readtable(pth_int);       % columns: Marker | MeanIntensity

% Rename for clarity (optional but recommended)
corrTbl.Properties.VariableNames = {'Marker','PearsonR_pixel','PearsonR_cell_counts'};
intTbl.Properties.VariableNames  = {'Marker','CellularMeanIntensity'};

% Match rows by marker
[isMatch, idxInt] = ismember(corrTbl.Marker, intTbl.Marker);

% Keep only markers present in both tables
corrTbl = corrTbl(isMatch, :);
intTbl  = intTbl(idxInt(isMatch), :);

% Combine into one table
combinedTbl = [corrTbl, intTbl(:,2)];

% Sort by pixel-wise Pearson R
combinedTbl = sortrows(combinedTbl, 'PearsonR_pixel', 'ascend');

% Plot: horizontal bar plot of pixel-wise Pearson R
markerCats = categorical( ...
    combinedTbl.Marker, ...
    combinedTbl.Marker ...
);

figure;
%barh(markerCats, combinedTbl.PearsonR_pixel);
%barh(markerCats, combinedTbl.CellularMeanIntensity);
barh(markerCats, combinedTbl.PearsonR_cell_counts);
%xlabel('Pearson R (Pixel-wise)');
xlim([0, 1]);
xticks(0:0.2:1); % Set x ticks to specified values
title('Markers vs Cellular Mean Intensity');
title('cellular pearson R');
grid on;

set(gcf, 'Renderer', 'painters');
%filename = 'svgs/pixel_level_instensities_pearsonR.svg';
%filename = 'svgs/cellular_pearson_R.svg';
filename = 'svgs/cell_counts_pearsonR.svg';
% saveas(gcf, filename);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% scatterplots for cell counts now:
pth_cd3e_csv = '<FIGURES_DIR>/codex_figure3/skin_cores_GT_vs_pred_counts_SOX10.csv';
cd3eData = readtable(pth_cd3e_csv);
cd3eCounts = cd3eData{:, 2};
predCounts = cd3eData{:, 3};

% Create scatter plot for CD3e counts vs predicted counts
figure('Position', [100, 100, 500, 500]); % Set figure size to be square
scatter(cd3eCounts, predCounts, 'filled', 'MarkerFaceColor', 'black');
hold on; % Hold on to add the y=x line
xlabel('CD3e Counts', 'FontSize', 14); % Increase font size
ylabel('Predicted Counts', 'FontSize', 14); % Increase font size
title('Scatter Plot of CD3e Counts vs Predicted Counts', 'FontSize', 16); % Increase font size
grid on;

% Set the x and y ticks to specified values
% xticks(0:5000:10000); % Fewer x ticks
% yticks(0:5000:10000); % Fewer y ticks

xticks(0:3500:7000); % Fewer x ticks
yticks(0:3500:7000); % Fewer y ticks

% Plot the y=x line
xLimits = xlim; % Get current x-axis limits
yLimits = ylim; % Get current y-axis limits
plot(xLimits, xLimits, 'r--', 'LineWidth', 1.5); % y=x line in red dashed style

set(gcf, 'Renderer', 'painters');
%filename = 'svgs/cd3e_counts_scatterplot.svg';
filename = 'svgs/sox10_counts_scatterplot.svg';
% saveas(gcf, filename);