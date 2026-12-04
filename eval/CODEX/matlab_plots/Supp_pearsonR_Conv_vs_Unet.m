% Paths
pth_int  = '<FIGURES_DIR>/codex_figure3/pearsonr_comparison_convnext_unet_skin_samples.csv';

% Read data
intTbl  = readtable(pth_int);       % columns: Channel,PearsonR_ConvNeXt,PearsonR_UNet

% Prepare categorical labels and data matrix for grouped horizontal bars
markerCats = categorical(intTbl.Channel, intTbl.Channel);
dataMat = [intTbl.PearsonR_UNet, intTbl.PearsonR_ConvNeXt];

figure;
% Create grouped horizontal bar plot
bh = barh(markerCats, dataMat, 'grouped');
xlabel('Pearson R (Pixel-wise)');
xlim([0, 1]);
xticks(0:0.2:1);
legend({'UNet', 'ConvNeXt'}, 'Location', 'bestoutside');
title('Cellular Pearson R by Marker and Model');
grid on;

set(gcf, 'Renderer', 'painters');
filename = 'svgs/conv_vs_unet_pearsonR.svg';
% saveas(gcf, filename);
