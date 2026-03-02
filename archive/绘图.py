import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np


def draw_spring(ax, x, y_start, y_end, width=0.2, coils=8):
    """绘制线性弹簧 (代表弹性墙体)"""
    length = y_end - y_start
    y_coords = np.linspace(y_start, y_end, coils * 2 + 3)
    x_coords = np.zeros_like(y_coords) + x

    # 构建弹簧的锯齿形状
    for i in range(1, len(y_coords) - 1):
        if i % 2 == 1:
            x_coords[i] = x + width
        else:
            x_coords[i] = x - width

    # 首尾直线连接
    x_coords[0], x_coords[-1] = x, x
    y_coords[1] = y_start + length * 0.05
    y_coords[-2] = y_end - length * 0.05

    ax.plot(x_coords, y_coords, 'k-', lw=1.5)


def draw_hysteretic_damper(ax, x, y_start, y_end, box_h=0.8, box_w=0.6):
    """绘制带滞回符号的阻尼器 (代表 Steel02 材料)"""
    center_y = (y_start + y_end) / 2

    # 上下连接线
    ax.plot([x, x], [y_start, center_y - box_h / 2], 'k-', lw=1.5)
    ax.plot([x, x], [center_y + box_h / 2, y_end], 'k-', lw=1.5)

    # 绘制方框
    rect = patches.Rectangle((x - box_w / 2, center_y - box_h / 2), box_w, box_h,
                             linewidth=1.5, edgecolor='k', facecolor='white', zorder=3)
    ax.add_patch(rect)

    # 在方框内绘制简化的 GMP (Steel02) 滞回环符号
    hw = box_w * 0.35  # half width
    hh = box_h * 0.3  # half height

    # 滞回环的四个顶点 (平行四边形模拟屈服)
    hx = [x - hw, x + hw * 0.3, x + hw, x - hw * 0.3, x - hw]
    hy = [center_y - hh, center_y + hh, center_y + hh, center_y - hh, center_y - hh]

    ax.plot(hx, hy, 'k-', lw=1.2, zorder=4)


# ---------------- 初始化画布 ----------------
fig, ax = plt.subplots(figsize=(6, 6))

# 设置楼层坐标
floor_width = 4
floor_1_y = 1
floor_2_y = 5

# 绘制上下楼层 (Floor i-1 和 Floor i)
ax.plot([-floor_width / 2, floor_width / 2], [floor_1_y, floor_1_y], 'k-', lw=4)  # 下层
ax.plot([-floor_width / 2, floor_width / 2], [floor_2_y, floor_2_y], 'k-', lw=4)  # 上层

# 添加地面阴影 (表示底层固定或楼层质量)
for i in np.linspace(-floor_width / 2, floor_width / 2, 15):
    ax.plot([i, i - 0.2], [floor_1_y, floor_1_y - 0.2], 'k-', lw=1)

# ---------------- 绘制并联组件 ----------------
# 1. 左侧：弹性墙体 (Elastic Connection)
spring_x = -1.0
draw_spring(ax, spring_x, floor_1_y, floor_2_y, width=0.25)
ax.text(spring_x - 0.4, (floor_1_y + floor_2_y) / 2,
        'Elastic Wall\n($K_e$)',
        ha='right', va='center', fontsize=12, family='serif')

# 2. 右侧：Steel02 阻尼器 (Hysteretic Damper)
damper_x = 1.0
draw_hysteretic_damper(ax, damper_x, floor_1_y, floor_2_y)
ax.text(damper_x + 0.4, (floor_1_y + floor_2_y) / 2,
        'Steel02 Damper\n(Giuffré-Menegotto-Pinto)',
        ha='left', va='center', fontsize=12, family='serif')

# ---------------- 添加标签和标注 ----------------
ax.text(-floor_width / 2 - 0.2, floor_1_y, 'Floor $i-1$', ha='right', va='center', fontsize=14, family='serif')
ax.text(-floor_width / 2 - 0.2, floor_2_y, 'Floor $i$', ha='right', va='center', fontsize=14, family='serif')

# 画一个表示层间位移的箭头
ax.arrow(floor_width / 2 + 0.2, floor_1_y, 0, floor_2_y - floor_1_y - 0.2,
         head_width=0.15, head_length=0.2, fc='k', ec='k')
ax.text(floor_width / 2 + 0.4, (floor_1_y + floor_2_y) / 2, 'Inter-story\nDrift ($u$)',
        ha='left', va='center', fontsize=12, family='serif')

# ---------------- 图形收尾 ----------------
ax.set_aspect('equal')
ax.axis('off')  # 隐藏坐标轴
plt.tight_layout()

# 保存为适用于论文的高清 PDF/PNG
# plt.savefig('parallel_damper_model.pdf', format='pdf', dpi=300, bbox_inches='tight')

plt.show()