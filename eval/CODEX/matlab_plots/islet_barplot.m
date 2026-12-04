% data made here: eval/pancreas_destain/islet_ROI_pearsonR.ipynb

pth_direct_csv = '<FIGURES_DIR>/pancreas_destain/islet_statistics_data/islet_ssim_direct.csv';
pth_postHE_csv = '<FIGURES_DIR>/pancreas_destain/islet_statistics_data/islet_ssim_postHE.csv';

% Load the data 
dataDirect = readtable(pth_direct_csv);
dataPostHE = readtable(pth_postHE_csv);

% Extract relevant data for bar plot
labels = {'DAPI', 'CPA', 'GCG', 'INS'};
valuesDirect = [mean(dataDirect.DAPI), mean(dataDirect.CPA), mean(dataDirect.GCG), mean(dataDirect.INS)];
valuesPostHE = [mean(dataPostHE.DAPI), mean(dataPostHE.CPA), mean(dataPostHE.GCG), mean(dataPostHE.INS)];

% Calculate standard error for error bars
semDirect = [std(dataDirect.DAPI)/sqrt(height(dataDirect)), std(dataDirect.CPA)/sqrt(height(dataDirect)), std(dataDirect.GCG)/sqrt(height(dataDirect)), std(dataDirect.INS)/sqrt(height(dataDirect))];
semPostHE = [std(dataPostHE.DAPI)/sqrt(height(dataPostHE)), std(dataPostHE.CPA)/sqrt(height(dataPostHE)), std(dataPostHE.GCG)/sqrt(height(dataPostHE)), std(dataPostHE.INS)/sqrt(height(dataPostHE))];

% 1. Perform T-Tests
pValues = zeros(1, length(labels));

% Using [~, p] to capture the second output (the p-value)
[~, pValues(1)] = ttest(dataDirect.DAPI, dataPostHE.DAPI);
[~, pValues(2)] = ttest(dataDirect.CPA,  dataPostHE.CPA);
[~, pValues(3)] = ttest(dataDirect.GCG,  dataPostHE.GCG);
[~, pValues(4)] = ttest(dataDirect.INS,  dataPostHE.INS);

% 2. Create Plot
figure;
barHandle = bar([valuesDirect; valuesPostHE]', 'grouped');
set(gca, 'XTickLabel', labels);
ylabel('SSIM');
%ylim([0 65]);
ylim([0 1.1])% Added a bit of headroom for brackets
title('Marker Correlation: Direct vs Post-HE');

% FIX: Pass barHandle directly to legend to exclude errorbars and lines
legend(barHandle, {'Direct', 'Post HE'}, 'Location', 'northeastoutside');
hold on;

% Add error bars (use 'HandleVisibility', 'off' as a secondary precaution)
errorbar(barHandle(1).XEndPoints, valuesDirect, semDirect, 'k', 'linestyle', 'none', 'HandleVisibility', 'off');
errorbar(barHandle(2).XEndPoints, valuesPostHE, semPostHE, 'k', 'linestyle', 'none', 'HandleVisibility', 'off');

% 3. Add Significance Brackets
for i = 1:length(labels)
    yMax = max(valuesDirect(i) + semDirect(i), valuesPostHE(i) + semPostHE(i));
    yBracket = yMax + 0.05; 
    
    xPos = [barHandle(1).XEndPoints(i), barHandle(2).XEndPoints(i)];
    
    % Draw bracket - added 'HandleVisibility', 'off' to keep legend clean
    line(xPos, [yBracket, yBracket], 'Color', 'k', 'LineWidth', 1, 'HandleVisibility', 'off');

    % Determine label based on p-value using scientific notation
    if pValues(i) < 0.001
        % Example output: *** (p=2.4e-04)
        txt = sprintf('*** (p=%.1e)', pValues(i));
    elseif pValues(i) < 0.01
        txt = sprintf('** (p=%.1e)', pValues(i));
    elseif pValues(i) < 0.05
        txt = sprintf('* (p=%.2f)', pValues(i));
    else
        txt = 'n.s.';
    end
    
    text(mean(xPos), yBracket + 0.02, txt, 'HorizontalAlignment', 'center', 'FontSize', 10);
end
hold off;

% Save the current figure
set(gcf, 'Renderer', 'painters');
%filename = 'svgs/islet_pearson_results_pearsonR.svg';
%filename = 'svgs/islet_pearson_results_RMSE.svg';
filename = 'svgs/islet_pearson_results_SSIM.svg';

% saveas(gcf, filename);