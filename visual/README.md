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
