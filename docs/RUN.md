# Run the code

In bash files, there is --config option for choosing the Any3DIS configuration. Ensure running Class-Agnostic 3DIS before OpenVocab + Open-Ended settings

1\) Class-Agnostic 3D Instance Segmentation:

```
sh scripts/mask_generator.sh <config>
```

2\) Open-Vocab 3D Instance Segmentation

```
sh scripts/mask_openvocab.sh <config>
```

3\) Open-Ended 3D Instance Segmentation

```
sh scripts/mask_freevocab.sh <config>
```


4\) Evaluation:
Please enter the specific path to your results before running evaluation!

```
sh scripts/eval_classagnostic.sh
sh scripts/eval_openvocab.sh
sh scripts/eval_freevocab.sh
```

5\) Visualization:
We use PyViz3D to visualize the predicted scene. Please enter the corresponding scene_id:
```
python visualization/visualize_scannet200.py
python visualization/visualize_scannetpp.py
```

6\) Misc:

Moreover, we provide a comprehensive suite of fine-grained 3DIS scripts for community evaluation. These include the unified Open3DIS | SAI3D reproducible source code, multiple feature aggregation strategies such as PointWise, SppWise, and WeightedSPP, as well as promptable 3DIS functionalities available in the ```util2d``` folder.