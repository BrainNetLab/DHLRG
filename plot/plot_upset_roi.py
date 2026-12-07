import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.patches as mpatches

# 1. Data preparation and loading
file_path = r"../data/SEEG/Patient_Channel_Information.xlsx"
df = pd.read_excel(file_path, sheet_name="Sheet1")

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']

# Define the seizure onset zone for each patient
patient_ez_dict = {
    1: 'Left Hippocampus', 2: 'Left Temporal', 3: 'Right Temporal',
    4: 'Right Hippocampus', 5: 'Right Temporal', 6: 'Right Temporal',
    7: 'Right Hippocampus', 8: 'Left Hippocampus', 9: 'Left Temporal',
    11: 'Right Temporal', 12: 'Right Hippocampus', 15: 'Left Frontal'
}

# Ensure correct data types
df['Patient'] = df['Patient'].astype(int)
df['ROI'] = df['ROI'].astype(str)
df['Zone'] = df['Zone'].astype(str)

# Aggregate by Patient and ROI
df_agg = df.groupby(['Patient', 'ROI']).agg(
    Channel_Count=('Channel', 'count'),
    Zone=('Zone', lambda x: x.mode()[0] if not x.mode().empty else 'NIZ')
).reset_index()

# Sort patients: group by onset zone
group_order = ['Left Hippocampus', 'Right Hippocampus', 'Left Temporal', 'Right Temporal', 'Left Frontal']
df_agg['Group'] = df_agg['Patient'].map(patient_ez_dict)
df_agg['Group'] = pd.Categorical(df_agg['Group'], categories=group_order, ordered=True)
df_agg = df_agg.sort_values(by=['Group', 'Patient'])

patients = df_agg['Patient'].unique().tolist()
rois = sorted(df_agg['ROI'].unique().tolist())

# Color schemes
zone_colors = {'EZ': '#E64B35', 'PZ': '#F39B7F', 'NIZ': '#8491B4'}
patient_group_colors = {
    'Left Hippocampus': '#B3CDE3', 'Right Hippocampus': '#FBB4AE',
    'Left Temporal': '#CCEBC5', 'Right Temporal': '#DECBE4', 'Left Frontal': '#FED9A6'
}

# 2. Start plotting
fig_width = max(16, len(rois) * 0.5)
fig = plt.figure(figsize=(fig_width, 12))
gs = fig.add_gridspec(2, 2, width_ratios=[2, 8], height_ratios=[3, 7], wspace=0.04, hspace=0.08)

ax_top = fig.add_subplot(gs[0, 1])
ax_left = fig.add_subplot(gs[1, 0])
ax_matrix = fig.add_subplot(gs[1, 1])

y_positions = np.arange(len(patients))
x_positions = np.arange(len(rois))

# 3.1 Center correspondence matrix
# Background bands
for i, patient in enumerate(patients):
    group = patient_ez_dict.get(patient, 'Unknown')
    color = patient_group_colors.get(group, '#ffffff')
    ax_matrix.axhspan(i - 0.4, i + 0.4, color=color, alpha=0.6, zorder=0)

# Enlarge and darken the background dots
X, Y = np.meshgrid(x_positions, y_positions)
ax_matrix.scatter(X, Y, s=100, color='#d3d3d3', zorder=1)

# Real points and connections
for x_idx, roi in enumerate(rois):
    roi_data = df_agg[df_agg['ROI'] == roi]
    y_indices = []
    for _, row in roi_data.iterrows():
        p_idx = patients.index(row['Patient'])
        y_indices.append(p_idx)
        point_size = 100 + row['Channel_Count'] * 30
        ax_matrix.scatter(
            x_idx, p_idx, s=point_size, color=zone_colors.get(row['Zone'], '#999999'),
            edgecolor='black', linewidth=1.5, zorder=3
        )
    if len(y_indices) > 1:
        ax_matrix.plot([x_idx, x_idx], [min(y_indices), max(y_indices)], color='black', linewidth=2.5, zorder=2)

ax_matrix.set_xlim(-0.5, len(rois) - 0.5)
ax_matrix.set_ylim(len(patients) - 0.5, -0.5)

# X-axis (ROI)
ax_matrix.set_xticks(x_positions)
ax_matrix.set_xticklabels(rois, rotation=90, fontsize=18)
ax_matrix.tick_params(axis='x', length=0, pad=5)

# Y-axis (patient labels on the right)
ax_matrix.yaxis.tick_right()
ax_matrix.set_yticks(y_positions)
ax_matrix.set_yticklabels([f"P{p}" for p in patients], fontsize=18)
ax_matrix.tick_params(axis='y', length=0, pad=10)

for spine in ax_matrix.spines.values():
    spine.set_visible(False)

# 3.2 Top stacked bar chart
top_EZ, top_PZ, top_NIZ = [], [], []
for roi in rois:
    roi_data = df[df['ROI'] == roi]
    counts = roi_data['Zone'].value_counts()
    top_EZ.append(counts.get('EZ', 0))
    top_PZ.append(counts.get('PZ', 0))
    top_NIZ.append(counts.get('NIZ', 0))

ax_top.bar(x_positions, top_NIZ, color=zone_colors['NIZ'], label='NIZ', width=0.6)
ax_top.bar(x_positions, top_PZ, bottom=top_NIZ, color=zone_colors['PZ'], label='PZ', width=0.6)
bottom_EZ = np.array(top_NIZ) + np.array(top_PZ)
ax_top.bar(x_positions, top_EZ, bottom=bottom_EZ, color=zone_colors['EZ'], label='EZ', width=0.6)

# Ensure X-axis alignment, fix Y-axis to 0-80 with interval 20
ax_top.set_xlim(-0.5, len(rois) - 0.5)
ax_top.set_ylim(0, 80)
ax_top.set_yticks(np.arange(0, 81, 20))
ax_top.set_xticks([])
ax_top.set_ylabel('Total Channels', fontsize=20, fontweight='bold')
ax_top.spines['top'].set_visible(False)
ax_top.spines['right'].set_visible(False)
ax_top.spines['bottom'].set_visible(False)
ax_top.tick_params(axis='y', labelsize=14, length=4, width=1.5)

leg = ax_top.legend(
    loc='upper right', title="Zone", frameon=False, fontsize=20,
    title_fontsize=20, bbox_to_anchor=(0.98, 1.2)
)
leg.get_title().set_fontweight('bold')

# 3.3 Left bar chart
patient_totals = df_agg.groupby('Patient')['Channel_Count'].sum().reindex(patients)
max_x = 80  # Fixed at 80

ax_left.barh(y_positions, patient_totals.values, color='#333333', height=0.6)

for i, v in enumerate(patient_totals.values):
    ax_left.text(v + max_x * 0.08, i, str(v), va='center', ha='left', fontsize=18)

ax_left.set_ylim(len(patients) - 0.5, -0.5)
ax_left.set_xlim(0, max_x)
ax_left.set_xticks(np.arange(0, max_x + 1, 20))
ax_left.set_xlabel('Total Channels', fontsize=20, fontweight='bold')
ax_left.set_yticks([])
ax_left.spines['top'].set_visible(False)
ax_left.spines['right'].set_visible(False)
ax_left.spines['left'].set_visible(False)
ax_left.invert_xaxis()
ax_left.tick_params(axis='x', labelsize=16, length=4, width=1.5)

# 3.4 Legend and layout
legend_patches = [
    mpatches.Patch(color=color, alpha=0.6, label=group)
    for group, color in patient_group_colors.items()
]

fig_leg = fig.legend(
    handles=legend_patches, loc='upper center', bbox_to_anchor=(0.45, 1),
    ncol=5, frameon=False, title="Patient Seizure Onset Zone",
    title_fontsize=20, fontsize=20
)
fig_leg.get_title().set_fontweight('bold')

# Adjust overall layout to leave space at the top
plt.subplots_adjust(left=0.05, right=0.88, top=0.88, bottom=0.2)
plt.savefig("../figures/Clinical_Upset_Plot.png", dpi=300, bbox_inches='tight')
plt.close(fig)