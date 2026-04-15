import json
import os
from pathlib import Path
try:
    from easydict import EasyDict as edict
except ImportError:
    class edict(dict):
        def __getattr__(self, name):
            try:
                return self[name]
            except KeyError as exc:
                raise AttributeError(name) from exc
        def __setattr__(self, name, value):
            self[name] = value


def get_config(model_name, dataset_name, config_file=""):
    """
    Get the task config of given dataset and model from config file.

    Parameters:
        config_file (str): Path to config file, if given an empty string, will use default config file.
        model_name (str): Name of model.
        dataset_name (str): Name of dataset.

    Returns:
        config (dict): config of the given dataset and model
    """
    if config_file == "":
        config_file = Path(__file__).parent / "config" / "config.json"
    with open(config_file, 'r') as f:
        config_all = json.load(f)
    model_common_args = config_all[model_name]['commonParams']
    model_dataset_args = config_all[model_name]['datasetParams'][dataset_name]
    dataset_args = config_all['datasetCommonParams'][dataset_name]
    # Support both legacy aligned/unaligned schema and flat schema.
    if isinstance(dataset_args, dict) and ("aligned" in dataset_args or "unaligned" in dataset_args):
        need_data_aligned = bool(model_common_args.get('need_data_aligned', True))
        dataset_args = dataset_args['aligned'] if (need_data_aligned and 'aligned' in dataset_args) else dataset_args['unaligned']

    config = {}
    config['model_name'] = model_name
    config['dataset_name'] = dataset_name
    config.update(dataset_args)
    config.update(model_common_args)
    config.update(model_dataset_args)
    feature_path = config['featurePath']
    candidates = [
        Path(feature_path),
        Path(__file__).resolve().parent / feature_path,
        Path(__file__).resolve().parent.parent / feature_path,
    ]
    resolved = None
    for c in candidates:
        if c.exists():
            resolved = str(c)
            break
    if resolved is None:
        dataset_root_dir = config_all.get('datasetCommonParams', {}).get('dataset_root_dir', "")
        resolved = os.path.join(dataset_root_dir, feature_path) if dataset_root_dir != "" else feature_path
    config['featurePath'] = resolved
    config = edict(config)

    return config
