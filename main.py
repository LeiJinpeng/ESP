from util.config import args
from util.device import device
from util.logger import info
from util.dataloader import load_data, join
from util.evaluator import evaluate
from model.graph import GraphData
from importlib import import_module
from util.config import apply_hyperparameters

apply_hyperparameters(args)

data = load_data(join(args.dataset_path, args.dataset), device=device)
model = getattr(import_module(f'model.{args.model}'), args.model)(args, GraphData(data))
format_dict = lambda d, s: str(d).replace("'", '').replace(', ', s)[1:-1]

info(f'Model: {args.model}')
info(f'Dataset: {args.dataset}')
info(f'Device: {device}')
info(f'Parameters: t={args.t}, a={args.a}')
info('-' * 100)

info('Training...')
best_performance = None

if hasattr(model, 'train_epoch'):
    for epoch in range(1, args.epoch + 1):
        model.train_epoch()
        if epoch % args.validation_interval:
            continue
        info('Evaluating...')
        measure = evaluate(model, k=args.topN, batch_size=100)
        if not best_performance or sum(1 for k, v in best_performance[1].items() if v > measure[k]) < len(measure) // 2:
            best_performance = (epoch, measure)
        info(f'Real-Time Ranking Performance (Top-{args.topN} Item Recommendation)')
        info('Current Performance:')
        info(f'Epoch {epoch}: {format_dict(measure, "  |  ")}')
        info('Best Performance:')
        info(f'Epoch {best_performance[0]}: {format_dict(best_performance[1], "  |  ")}')
        info('-' * 100)
        info('Training...')
else:
    measure = evaluate(model, k=args.topN, batch_size=100)
    best_performance = (0, measure)
    info(f'Real-Time Ranking Performance (Top-{args.topN} Item Recommendation)')
    info(f'Performance: {format_dict(measure, "  |  ")}')

info('Finish')
