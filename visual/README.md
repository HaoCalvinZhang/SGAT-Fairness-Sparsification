# Open the live GPU lab from VS Code Remote SSH

The lab runs on your allocated GPU node. Your browser reaches it through the Deception login node that VS Code is connected to:

```text
Browser → VS Code forwarded port → deception02:18765 → SSH tunnel → a100-07:8765
```

## Stop the lab and tunnel

1. In the **VS Code terminal on `deception02`** running `ssh -N`, press **Ctrl+C** to stop the tunnel. If the command printed `Address already in use` and returned to a prompt, that attempt already exited. Stop the tunnel in the terminal where SSH is still running.
2. In the **OnDemand terminal on `a100-07`** running `./visual.sh`, press **Ctrl+C** to stop the lab. This leaves your OnDemand allocation available for restarting.
3. You can keep the **18765** entry in VS Code’s **Ports** panel for the next run. To remove the forward as well, right-click the entry and choose **Stop Forwarding Port**.

## Start or restart

1. **OnDemand terminal on the GPU node.** Check the hostname and start the server:

   ```bash
   hostname -s
   cd "/people/dass304/dass304/Support Graph/SGAT-Fairness-Sparsification"
   PYTHON="$HOME/.conda/envs/py312/bin/python" ./visual.sh --device cuda --port 8765
   ```

   Wait for `FairSparsePart lab on http://127.0.0.1:8765/` and leave this terminal open. The command uses the `py312` interpreter directly, including in shells where `conda activate` reports that initialization is required.

2. **VS Code terminal on the login node.** Start the tunnel and leave it running. Replace `a100-07` with the hostname from step 1 if your next allocation uses a different node.

   ```bash
   ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:18765:127.0.0.1:8765 dass304@a100-07
   ```

   A working tunnel normally stays silent. If VS Code is already connected directly to the allocated GPU node, skip this step and forward **8765** in step 3.

3. **VS Code Ports panel.** Select **Forward a Port**, enter **18765**, and click **Open in Browser** on that row. If the row already exists, just click **Open in Browser**. Use the address VS Code displays, since it may assign a different port on your laptop. The root page (`/`) runs live experiments. Append `/demo/` to open the saved GPU recordings.

## Check the connection

From a **second VS Code terminal on `deception02`**, check the forwarded endpoint:

```bash
curl --max-time 5 http://127.0.0.1:18765/health
```

Expect JSON with `"ready": true` and `"device": "cuda"`. If it times out, run this in a **second OnDemand terminal on the GPU node**:

```bash
curl --max-time 5 http://127.0.0.1:8765/health
```

If the GPU-side check succeeds but the login-node check fails, recheck the tunnel’s destination hostname and ports. If both checks succeed, reopen the forwarded address from the VS Code **Ports** panel.

If SSH reports `Address already in use` for **18765**, check its health first. You can reuse a healthy tunnel. Otherwise choose a free login-node port such as **18766**: change only the first port in `-L`, then forward that same port in VS Code. The GPU server still uses **8765**.

## Run inside JupyterLab

1. Open [Run_in_Jupyter.ipynb](Run_in_Jupyter.ipynb) in your OnDemand session, choose the **py312** kernel and select **Run All Cells**. One interactive lab opens inline.
2. In the left settings panel, choose **Sparsify** or **Partition**. The **Device** dropdown starts on **GPU (CUDA)** if the kernel can use its first visible GPU. On a CPU-only kernel it starts on **CPU**. You can also select CPU explicitly on a GPU node.
3. Adjust the graph, budget or part count and fairness weights. Click **Run experiment** or **Compare methods**. Each run uses the selected device. The header shows the actual backend and the path above the panel identifies your saved run. Click **Replay** or drag the epoch slider to review it.

The notebook uses the `anywidget` extension included in the project requirements. If the output says **No version of module anywidget is registered**, refresh the entire JupyterLab browser tab so it loads the extension, then rerun the **Interactive lab** cell. If you reopened the notebook with a new kernel, select **Run All Cells**.

If an older run shows **Failed to fetch dynamically imported module: blob:https://ondemand.pnl.gov/**, choose **Kernel → Restart Kernel and Run All Cells** once. The updated notebook code loads the lab's JavaScript through the active OnDemand session's authenticated HTTPS files route. Restarting the kernel keeps the Slurm allocation.

## Graph Visualizer

Open **Graph Visualizer** below the graph and select **Compute**. You can do this before training, after a run or while inspecting a replay. In JupyterLab, use **Kernel → Restart Kernel and Run All Cells** to load an updated checkout into an existing session.

* **Positions.** The initial view uses the supplied coordinates. Compute detects communities on the original undirected graph, places the communities in 2D, and refines nearby node positions using their edges. The layout uses topology alone. Node colors continue to identify the group or predicted partition shown in the legend. [Louvain community detection](https://arxiv.org/abs/0803.0476) · [Fruchterman–Reingold graph drawing](https://doi.org/10.1002/spe.4380211102)
* **Large graphs.** The lab draws up to 320 original nodes. It allocates display slots by community size and selects neighboring vertices within communities. On Cora, all 2,708 nodes and 5,278 edges inform the layout. The computed view contains 320 nodes and 524 edges between them. Model fitting and metrics use the complete input graph.
* **Save and reset.** Compute automatically saves the node IDs and positions for this topology. They carry across methods, epochs and tasks. The notebook and live server share the `layouts/` directory under `FAIRSPARSEPART_SCRATCH` (default `/rcfs/scratch/dass304/Fair`). The standalone HTML stores layouts in the browser that opened the file. **Reset** clears the saved drawing for the current graph and restores its original view.
* **Read the edges.** Solid lines show retained edges in sparsification and internal edges in partitioning. Rust-colored dashed lines show removed or cut edges. Toggle **Show removed** to hide or reveal them. **Original** shows the input edges at the same positions. Hover a node to see its ID, group and retained/original neighbor counts.
* **Partition boundaries** shades nearby nodes of the same part in their legend color. A part can appear as several separate regions. The outlines follow the visible nodes during training and replay, so on a sampled graph they show only the displayed subset. Uncheck **Partition boundaries** to hide them without moving nodes. **Original** temporarily hides them too. Saved HTML replays remember the checkbox setting.

**Save replay** includes the computed positions in the downloaded HTML. You can open it offline and scrub the recorded frames. [Example Cora replay from the A100 notebook](/rcfs/scratch/dass304/Fair/cora-visualizer-fc1ioz7p/cora-replay.html) · [Preview image](/rcfs/scratch/dass304/Fair/cora-visualizer-fc1ioz7p/cora-retained-and-removed.png)

## View or run structural fairness partitioning

In the live lab or notebook, select **Partition → Method → Structural fairness partitioning**. Type a whole number from 2 to 16 in **Number of parts**. The default is 3. Adjust the **Structural fairness weights** and click **Run experiment** to fit the balanced GNN. **Compare methods** uses the same part count for every method.

For each part to favor a particular neighbor relationship, use **Within-part mixing target** in the left panel.

1. Choose **High homophily (same value)** or **High heterophily (different values)**. Choose **Node group** or **Training class label** as the attribute. For Karate these correspond to degree stratum and club membership, respectively.
2. Choose **Edge-weighted** to give eligible internal edges equal weight, or **Node-weighted** to give each supported vertex equal weight. Adjust **Mixing weight** to trade the target against the other objectives. Optionally enter a **Minimum target rate in every part**, such as `0.70`.
3. Click **Run experiment**. The per-part table reports the achieved rate, eligible internal edges and supported nodes. **No support** means the part has no internal edge joining two vertices with known values. If a minimum was requested, the audit reports whether every part met it.

Saved examples from the A100 show the same Karate graph partitioned both ways. [Edge homophily replay](/rcfs/scratch/dass304/Fair/partition-mixing-sh0ve49g/karate_learned_homophily_edge/replay.html) · [Node heterophily replay](/rcfs/scratch/dass304/Fair/partition-mixing-sh0ve49g/karate_learned_heterophily_node/replay.html)

Open [FairSparsePart.html](FairSparsePart.html) directly, or use `/demo/`, to replay the bundled GPU runs. **Recorded GPU partitioning** opens the saved PyTorch run. In this standalone file, **Partition → Structural fairness partitioning (balanced swaps) → Run experiment** starts the small JavaScript solver on your browser’s CPU. Offline comparisons include cached METIS results for 2, 3, 4 and 6 parts and skip METIS for other counts.

## Compare supervised sparsifiers

In the live lab or notebook, **Input graph** offers **Cora (public split)** and **Cora (tunedGNN split)**. Both use the same 2,708 nodes and 5,278 undirected edges. The public split uses Planetoid's masks. The tunedGNN split uses the upstream seed-123 masks. Each has 140 training, 500 validation and 1,000 test nodes. The graph layout follows the topology across the two choices. The model trains and the comparison table groups results by the selected split.

To run the tunedGNN full-graph comparison in Jupyter, choose **Cora (tunedGNN split) → Sparsify → Full graph · reference**, leave **Classifier backbone** at **Dataset default**, click **Set accuracy-only weights**, then **Run experiment**. Each run uses the displayed seed. In the notebook settings cell, `graph = "cora-tunedgnn"` opens the same split and `graph = "cora"` opens the public split.

With seed 7, the full-graph test accuracy was **85.1%** on the tunedGNN split and **78.6%** on the public split, each with its own preset. Across seeds 7, 13, 23, 37 and 53, the means were **84.94%** and **80.44%**, respectively. The [project README](../README.md) gives the benchmark protocol.

**Training settings → Classifier backbone** selects the model trained on each sparse method's retained edges. **Dataset default** selects **Tuned GCN** on either Cora split and **Legacy two-layer GCN** on the smaller graphs. Select a model explicitly to compare architectures on the same split. The run header and comparison table identify the classifier used in each fit.

The public Cora preset uses three 256-channel layers, dropout 0.5, learning rate 0.003, weight decay 0.0005 and 500 epochs. The tunedGNN split uses three 512-channel layers, dropout 0.7, learning rate 0.001, weight decay 0.0005 and 500 epochs. Explicitly selecting **Tuned GCN** on another bundled graph also uses this upstream configuration. You can edit each setting. Changing the classifier preserves the current fairness weights. **Set accuracy-only weights** sets classification to one and the fairness penalties to zero. In the notebook, `epochs = None` uses the model preset, and a numeric value sets the epoch count for the initial graph. The standalone HTML replays saved PyTorch runs and uses its browser logistic readout for new local sparsification runs.

In the notebook or live lab, choose **Sparsify** and the **Learned** method. Expand **Training settings → Sparse edge policy**. **Plain Gumbel (no task prior)** uses the downstream-trained edge scorer. **Task-guided (default)** also uses the training-label prior, individual edge loss gradients and a decreasing sampling-noise scale. Both run the common supervised classifier on the device you selected.

To reproduce the Karate comparison, select **Zachary Karate Club**, set **Edge budget** to **50%** (39 edges) and **Epochs** to **40**. Run each learned policy once; their names appear separately in the comparison table. **Compare methods** runs the chosen learned policy and the baselines. The [project README](../README.md#matched-sparsification-results) gives the five-seed results and the exact protocol. The bundled standalone file replays historical A100 runs and offers its original JavaScript demonstration.
