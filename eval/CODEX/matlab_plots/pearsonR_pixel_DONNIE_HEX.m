% Paths
% data made here: eval/CODEX/7_compare_DONNIE_to_HEX_pixel.ipynb
% data made here: eval/CODEX/7_compare_DONNIE_to_HEX_patch.ipynb

% pth_int  = '<FIGURES_DIR>/codex_figure3/pearsonr_comparison_DONNIE_HEX_pixel_skin_samples.csv';
pth_int  = '<FIGURES_DIR>/codex_figure3/pearsonr_comparison_DONNIE_HEX_patch_skin_samples.csv';

% Read data
intTbl  = readtable(pth_int);       % columns: Channel,PearsonR_ConvNeXt,PearsonR_HEX

% Prepare categorical labels and data matrix for grouped horizontal bars
markerCats = categorical(intTbl.Channel, intTbl.Channel);
dataMat = [intTbl.PearsonR_HEX, intTbl.PearsonR_ConvNeXt];

figure;
% Create grouped horizontal bar plot
bh = barh(markerCats, dataMat, 'grouped');
xlabel('Pearson R (Pixel-wise)');
xlim([0, 1]);
xticks(0:0.2:1);
legend({'HEX', 'DONNIE'}, 'Location', 'bestoutside');
title('Patch Pearson R by Marker and Model (224 pixels)');
grid on;

set(gcf, 'Renderer', 'painters');
filename = 'svgs/DONNIE_vs_HEX_pearsonR_patch.svg';
% saveas(gcf, filename);
