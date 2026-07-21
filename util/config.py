import argparse

HYPER_PARAMS = {
    "ESP_GF": {
        "yelp2018": {"t": 0.7, "a": 0.6},
        "gowalla": {"t": 0.9, "a": 0.9},
        "amazon-book": {"t": 0.5, "a": 0.5}
    },
    "ESP_GD": {
        "yelp2018": {"t": 0.15, "a": 0.6},
        "gowalla": {"t": 0.12, "a": 0.6},
        "amazon-book": {"t": 0.1, "a": 0.7}
    }
}


class AlignedHelpFormatter(argparse.HelpFormatter):
    def _format_action_invocation(self, action):
        opts = action.option_strings
        return f'{opts[0]:<3}, {opts[1]}' if len(opts) > 1 else opts[0] if opts else ''


parser = argparse.ArgumentParser(formatter_class=lambda prog: AlignedHelpFormatter(prog, max_help_position=40))
parser.add_argument('-m', '--model', default='ESP_GF', help='Model for training', metavar='')
parser.add_argument('-d', '--dataset', default='yelp2018', help='Dataset to train on', metavar='')
parser.add_argument('-dp', '--dataset_path', default='dataset', help='Path to dataset directory', metavar='')
parser.add_argument('-bs', '--batch_size', default=2048, type=int, help='Batch size', metavar='')
parser.add_argument('-e', '--epoch', default=100, type=int, help='Number of epochs', metavar='')
parser.add_argument('-es', '--embedding_size', default=64, type=int, help='Embedding size', metavar='')
parser.add_argument('-vi', '--validation_interval', default=10, type=int, help='Epochs between validations', metavar='')
parser.add_argument('-tn', '--topN', default=20, type=int, help='Top N items for recommendation', metavar='')
parser.add_argument('-t', '--t', type=float, help='Temperature coefficient', metavar='')
parser.add_argument('-a', '--a', type=float, help='Degree matrix power', metavar='')

args = parser.parse_args()


def apply_hyperparameters(args):
    if args.model in HYPER_PARAMS:
        if args.dataset in HYPER_PARAMS[args.model]:
            for k, v in HYPER_PARAMS[args.model][args.dataset].items():
                if getattr(args, k) is None:
                    setattr(args, k, v)
