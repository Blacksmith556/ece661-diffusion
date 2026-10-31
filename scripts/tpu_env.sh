# TPU runtime env for the ece661 v6e-1 VMs. torch_xla 2.8 reads ACCELERATOR_TYPE from the tpu-env metadata,
# but these VMs publish TPU_ACCELERATOR_TYPE, so skip the metadata query and describe the single chip by hand.
export PJRT_DEVICE=TPU
export TPU_SKIP_MDS_QUERY=1
export TPU_ACCELERATOR_TYPE=v6e-1
export TPU_PROCESS_BOUNDS=1,1,1
export TPU_CHIPS_PER_PROCESS_BOUNDS=1,1,1
export TPU_WORKER_ID=0
export CLOUD_TPU_TASK_ID=0
export TPU_WORKER_HOSTNAMES=localhost
