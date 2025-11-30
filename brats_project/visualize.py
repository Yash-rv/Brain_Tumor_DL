import json
import matplotlib.pyplot as plt
import os


def plot_metrics(metrics_a, metrics_b, labels=('paper', 'ours'), out_dir='brats_project/results'):
    os.makedirs(out_dir, exist_ok=True)
    # metrics dict contains 'accuracy' and 'per_class' mapping
    acc = [metrics_a['accuracy'], metrics_b['accuracy']]
    plt.figure()
    plt.bar(labels, acc)
    plt.title('Overall Accuracy')
    plt.savefig(os.path.join(out_dir, 'accuracy.png'))

    # per-class dice
    classes = ['necrotic', 'edema', 'enhancing']
    # JSON keys are now full names
    dice_a = [metrics_a['per_class'][c]['dice'] for c in classes]
    dice_b = [metrics_b['per_class'][c]['dice'] for c in classes]
    x = range(len(classes))
    plt.figure()
    plt.bar([p - 0.15 for p in x], dice_a, width=0.3, label=labels[0])
    plt.bar([p + 0.15 for p in x], dice_b, width=0.3, label=labels[1])
    plt.xticks(x, classes)
    plt.legend()
    plt.title('Per-class Dice')
    plt.savefig(os.path.join(out_dir, 'dice_per_class.png'))

    print('Saved plots to', out_dir)


if __name__ == '__main__':
    # convenience: if metrics json files exist, plot them
    a = 'brats_project/results/paper_metrics.json'
    b = 'brats_project/results/ours_metrics.json'
    if os.path.exists(a) and os.path.exists(b):
        ma = json.load(open(a))
        mb = json.load(open(b))
        plot_metrics(ma, mb)
