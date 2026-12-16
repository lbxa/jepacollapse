---
name: burst-terminal
description: Open or recover a Jupyter terminal on NYU Burst through Open OnDemand, including after a 500 Proxy Error or an expired node. Locate and verify the remote jepacollapse checkout or another requested repository.
---

# Open a Burst terminal

Use Computer Use in the user's browser. Start from the [NYU Burst Open OnDemand dashboard](https://ood.burst.hpc.nyu.edu/pun/sys/dashboard/activejobs).
The repository defaults to `~/jepacollapse`. Use the user's requested path or branch when supplied.

1. If a terminal works, reuse it. After a proxy or node DNS error, return to the dashboard. Refresh **My Interactive Sessions**. Reconnect to a usable Jupyter session or wait for one that is starting. A node URL from an expired session will not follow the replacement.
2. When a new session is needed, choose **Interactive Apps → Jupyter Notebook**. For shell access the demonstrated settings were zero GPUs, the `interactive` partition, the home directory and six hours. Use the relevant existing account and adjust the duration if requested. Keep training resources separate from this terminal.
3. Click **Launch** once. Wait for the new session card to offer **Connect to Jupyter**. Provisioning can take several minutes. Recheck that card after a delay, even if the node first appears in Active Jobs. If the session fails, inspect its status before retrying. Avoid duplicate allocations.
4. Click **Connect to Jupyter**. In the new tab choose **File → New → Terminal** or the **Terminal** entry under **New**. Focus the terminal and wait for a prompt.
5. Run `cd ~/jepacollapse && pwd && git status --short --branch` with the requested path substituted as needed. If the directory is missing, list the home directory and locate the checkout. Confirm the path and branch from the displayed output. A terminal canvas may require a screenshot to read the prompt.

If a batch job was already submitted, check its ID in Active Jobs or with
`squeue -j JOB_ID` and inspect its saved log before considering a retry.
Losing a Jupyter session can leave the Slurm job running. Recovering the
terminal alone does not require a new training job or changes to the checkout.
