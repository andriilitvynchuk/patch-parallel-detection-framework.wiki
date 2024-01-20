I want to discuss deeper `SimpleRunner`, `SimpleRunnerManager`, `SimplePipeline`, and `SimpleDeepModel`. Generally, you don't need to read the code of them, you just need to know which methods to implement.
## Base classes description
### [SimpleRunner](https://github.com/litvinich/patch-parallel-detection-framework/blob/master/dronedet/base/simple_runner.py)
The `SimpleRunner` separates process(es) that receive something, process it and send the result to the next Runners. It has parents from whom it RECEIVES information (`_receive_from_parents`). Also, it has children who send data that it has (`_send_to_children`). Each Runner implements the interface which defines how it wants other runners to connect with them (`_create_connector`) and how to send information to the other Runners (`send_data_to_connector`) to make it independent from each other. In most cases, you will only need to add params loading from config and define `_init_run` and `_process` functions. If you want to create your type of Runner you can look at the implementation of RunnerManager as an example of extending functionality. Here is a good example of `Runner` [implementation](https://github.com/litvinich/patch-parallel-detection-framework/blob/master/dronedet/models/detection_batch_runner.py).

### [SimpleRunnerManager](https://github.com/litvinich/patch-parallel-detection-framework/blob/master/dronedet/base/simple_runner_manager.py)
The main idea of `RunnerManager` is to work with cameras in parallel. (e.g. Runner is mostly used for BATCH work - models inference, getting images from the camera, but after models inference, we need to do tracking, events checking, and visualization and it all can be optimized to run in parallel per each camera. This manager runs several mini-runners inside of it (number of mini-runners == number of cameras). It implements senders and receivers for connecting with Runner or another RunnerManager. The methods are the same as in SimpleRunner, the main difference is that some methods have extra "camera_index" param. Again, you don't need to change anything but reading data from configs, `_init_run`, `_process`, and `_get_number_of_mini_runners` methods. Here is a good example of `RunnerManager` [implementation](https://github.com/litvinich/patch-parallel-detection-framework/blob/master/dronedet/models/tracker_runner_manager.py).

### [SimplePipeline](https://github.com/litvinich/patch-parallel-detection-framework/blob/master/dronedet/base/simple_pipeline.py)
It is very simple, here we connect all our nodes. We need to implement `__init__` and `connect_runners` methods. Let's look at our implementation of the pipeline:
```
class DroneDetPipeline(SimplePipeline):
    def __init__(self, config: Dict[str, Any]):
        self.read_images_to_batch_runner = ReadImagesToBatchRunner(config=config["read_images"], global_config=config)
        self.detection_batch_runner = DetectionBatchRunner(config=config["detector"], global_config=config)
        self.tracker_runner_manager = TrackerRunnerManager(config=config["tracker"], global_config=config)
        self.visualization_runner_manager = VisualizationRunnerManager(
            config=config["visualization"], global_config=config
        )

    def connect_runners(self) -> None:
        self.read_images_to_batch_runner.add_child(
            self.detection_batch_runner, dict_keys=["images_gpu", "meta", "crop_meta"]
        )
        self.read_images_to_batch_runner.add_child(
            self.visualization_runner_manager, dict_keys=["images_cpu", "meta"], unbatch_keys=["images_cpu", "meta"]
        )
        self.detection_batch_runner.add_child(
            self.tracker_runner_manager, dict_keys=["bboxes"], unbatch_keys=["bboxes"]
        )
        self.tracker_runner_manager.add_child(self.visualization_runner_manager, dict_keys=["bboxes_with_tracks"])

def run(cfg: DictConfig) -> None:
    print(OmegaConf.to_yaml(cfg))
    pipeline = DroneDetPipeline(config=cfg)  # type: ignore
    pipeline.connect_runners()
    pipeline.start()
    pipeline.join()
```
We have different connections here:
1. `SimpleRunner` to `SimpleRunner`: 
```
self.read_images_to_batch_runner.add_child(
            self.detection_batch_runner, dict_keys=["images_gpu", "meta", "crop_meta"]
        )
```
It is the simplest connection. Here we define `dict_keys` which we want to send from `read_images_to_batch_runner` to `detection_batch_runner`.

2. `SimpleRunner` to `SimpleRunnerManager`:
```
self.detection_batch_runner.add_child(
            self.tracker_runner_manager, dict_keys=["bboxes"], unbatch_keys=["bboxes"]
        )
```
Here we additionally specify that we want `bboxes` to be unbatched.

3. `SimpleRunnerManager` to `SimpleRunner`. We don't have it there but it is as simple as previous ones. Let's assume we want to send something from a tracking back to the detection node.
```
self.tracker_runner_manager.add_child(self.detection_batch_runner, dict_keys=["bboxes_with_tracks"], batch_keys=["bboxes_with_tracks"])
```
Here you can see `batch_keys` instead of `unbatch_keys`. It works exactly the opposite way: we collect `bboxes` from each camera and batch it for the `SimpleRunner`.


### [SimpleDeepModel](https://github.com/litvinich/patch-parallel-detection-framework/blob/master/dronedet/base/simple_deep_model.py)
We can test different models which have different implementations but we want 1 interface. This class provides this interface. It has a bunch of methods and implements that can simplify life: loading main staff from config, and doing GPU & CPU preprocessing. You need to implement additional config loading, `_load_model` and `forward_batch` methods. Here is a great implementation for [YoloV5Model](https://github.com/litvinich/patch-parallel-detection-framework/blob/master/dronedet/models/yolov5.py).

## [Hydra](https://hydra.cc/docs/intro/) config system
For the main config system, I have chosen `Hydra`:
1. We can split the config parts into subconfigs which significantly improves readability and easiness of maintenance. Each config section is represented as a folder which brings the structure.
2. We can inherit base configs and change only some parts of it which will be highlighted and well understood not only by the creator. No need for additional `diff` tools.
3. We can change parts of the config on the fly via `CLI`. No need for an additional `argparser` or the creation of a separate config for fast check.

Possibility for this pipeline:
```
python -m dronedet.run
python -m dronedet.run detector=retinanet # changing complete section of config. In this case: change the model
python -m dronedet.run detector.params.device=cpu # changing particular settings on the fly without argparse
python -m dronedet.run cameras="[video, video2]" # combining different cameras on the fly
```
Also, I can inherit the config. Assuming I create `inherit.yaml` in the `dronedet/conf` folder:
```
defaults:
  - config
  - _self_

detector:
    params:
        device: cpu
````
This config inherits the main config and changes the device. Now the effect will be the same for those 2 strings:
```
python -m dronedet.run detector.params.device=cpu
python -m dronedet.run --config-name inherit
```