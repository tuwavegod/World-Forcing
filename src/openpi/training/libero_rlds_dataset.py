"""
RLDS-based data loader for LIBERO.
Adapted from droid_rlds_dataset.py for LIBERO dataset format.
"""

import logging
from pathlib import Path
from typing import Optional

import tqdm


class LiberoRldsDataset:
    def __init__(
        self,
        data_dir: str,
        batch_size: int,
        *,  # Force keyword-only arguments
        shuffle: bool = True,
        action_chunk_size: int = 16,
        max_loaded_steps_per_episode: int = 100,
        # Reduce this if you are running out of memory, but careful -- below ~100k shuffling is not sufficiently random.
        shuffle_buffer_size: int = 50_000,
        num_parallel_reads: int = -1,  # -1 == tf.data.AUTOTUNE
        num_parallel_calls: int = -1,  # -1 == tf.data.AUTOTUNE
        dataset_names: Optional[list] = None,  # Which LIBERO datasets to use
    ):
        # Import tensorflow here to not make it mandatory in case RLDS data loader is not used.
        import dlimp as dl
        import tensorflow as tf
        import tensorflow_datasets as tfds

        # Configure Tensorflow with *no GPU devices* (to prevent clobber with PyTorch / JAX)
        tf.config.set_visible_devices([], "GPU")

        # Default to all 4 LIBERO datasets
        if dataset_names is None:
            dataset_names = [
                "libero_10_no_noops",
                "libero_goal_no_noops",
                "libero_object_no_noops",
                "libero_spatial_no_noops",
            ]

        logging.info(f"Loading LIBERO datasets: {dataset_names}")

        # Load and combine multiple LIBERO datasets
        datasets = []
        for dataset_name in dataset_names:
            try:
                builder = tfds.builder(dataset_name, data_dir=data_dir, version="1.0.0")
                dataset = dl.DLataset.from_rlds(
                    builder, split="train", shuffle=shuffle, num_parallel_reads=num_parallel_reads
                )
                datasets.append(dataset)
                logging.info(f"✓ Loaded {dataset_name}")
            except Exception as e:
                logging.warning(f"Failed to load {dataset_name}: {e}")

        if not datasets:
            raise ValueError(f"No datasets could be loaded from {data_dir}")

        # Combine all datasets
        if len(datasets) > 1:
            # Interleave datasets for better mixing
            dataset = datasets[0]
            for ds in datasets[1:]:
                dataset = dataset.concatenate(ds)
        else:
            dataset = datasets[0]

        # Repeat dataset so we never run out of data.
        dataset = dataset.repeat()

        def restructure(traj):
            """Reformat observation and action keys, sample language instruction."""
            # LIBERO format:
            # - observation: dict with 'image', 'wrist_image', 'state'
            # - action: 7-dim (6 joint positions + 1 gripper)
            # - language_instruction: text instruction
            
            actions = traj["action"]
            image = traj["observation"]["image"]
            wrist_image = traj["observation"]["wrist_image"]
            state = traj["observation"]["state"]
            instruction = traj["language_instruction"]

            return {
                "actions": actions,
                "observation": {
                    "image": image,
                    "wrist_image": wrist_image,
                    "state": state,
                },
                "prompt": instruction,
            }

        dataset = dataset.traj_map(restructure, num_parallel_calls)

        def chunk_actions(traj):
            """Splits episode into action chunks."""
            traj_len = tf.shape(traj["actions"])[0]

            # For each step in the trajectory, construct indices for the next n actions
            action_chunk_indices = tf.broadcast_to(
                tf.range(action_chunk_size)[None],
                [traj_len, action_chunk_size],
            ) + tf.broadcast_to(
                tf.range(traj_len)[:, None],
                [traj_len, action_chunk_size],
            )

            # Cap to length of the sequence --> final chunks will repeat the last action
            action_chunk_indices = tf.minimum(action_chunk_indices, traj_len - 1)

            # Gather the actions for each chunk
            traj["actions"] = tf.gather(traj["actions"], action_chunk_indices)
            return traj

        dataset = dataset.traj_map(chunk_actions, num_parallel_calls)

        # Flatten: map from trajectory dataset to dataset of individual action chunks
        dataset = dataset.flatten(num_parallel_calls=num_parallel_calls)

        # Decode images: RLDS saves encoded images, only decode now for efficiency
        def decode_images(traj):
            traj["observation"]["image"] = tf.io.decode_image(
                traj["observation"]["image"], expand_animations=False, dtype=tf.uint8
            )
            traj["observation"]["wrist_image"] = tf.io.decode_image(
                traj["observation"]["wrist_image"], expand_animations=False, dtype=tf.uint8
            )
            return traj

        dataset = dataset.frame_map(decode_images, num_parallel_calls)

        # Shuffle, batch
        dataset = dataset.shuffle(shuffle_buffer_size)
        dataset = dataset.batch(batch_size)
        # Note =>> Seems to reduce memory usage without affecting speed?
        dataset = dataset.with_ram_budget(1)

        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle

    def __iter__(self):
        yield from self.dataset.as_numpy_iterator()

    def __len__(self):
        # Approximate number of samples in LIBERO datasets
        # This is a rough estimate based on the 4 datasets combined
        return 100_000

