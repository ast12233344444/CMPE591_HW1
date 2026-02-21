import os
import multiprocessing
from multiprocessing import Process

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms

import environment


class Hw1Env(environment.BaseEnv):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def _create_scene(self, seed=None):
        if seed is not None:
            np.random.seed(seed)
        scene = environment.create_tabletop_scene()
        r = np.random.rand()
        if r < 0.5:
            size = np.random.uniform([0.02, 0.02, 0.02], [0.03, 0.03, 0.03])
            environment.create_object(scene, "box", pos=[0.6, 0., 1.1], quat=[0, 0, 0, 1],
                                      size=size, rgba=[0.8, 0.2, 0.2, 1], friction=[0.02, 0.005, 0.0001],
                                      density=4000, name="obj1")
        else:
            size = np.random.uniform([0.02, 0.02, 0.02], [0.03, 0.03, 0.03])
            environment.create_object(scene, "sphere", pos=[0.6, 0., 1.1], quat=[0, 0, 0, 1],
                                      size=size, rgba=[0.8, 0.2, 0.2, 1], friction=[0.2, 0.005, 0.0001],
                                      density=4000, name="obj1")
        return scene

    def state(self):
        obj_pos = self.data.body("obj1").xpos[:2]
        if self._render_mode == "offscreen":
            self.viewer.update_scene(self.data, camera="topdown")
            pixels = torch.tensor(self.viewer.render().copy(), dtype=torch.uint8).permute(2, 0, 1)
        else:
            pixels = self.viewer.read_pixels(camid=1).copy()
            pixels = torch.tensor(pixels, dtype=torch.uint8).permute(2, 0, 1)
            pixels = transforms.functional.center_crop(pixels, min(pixels.shape[1:]))
            pixels = transforms.functional.resize(pixels, (128, 128))
        return obj_pos, pixels

    def step(self, action_id):
        if action_id == 0:
            self._set_joint_position({6: 0.8})
            self._set_ee_in_cartesian([0.4, 0, 1.065], rotation=[-90, 0, 180], n_splits=50)
            self._set_ee_in_cartesian([0.8, 0, 1.065], rotation=[-90, 0, 180], n_splits=50)
            self._set_ee_in_cartesian([0.4, 0, 1.065], rotation=[-90, 0, 180], n_splits=50)
            self._set_joint_position({i: angle for i, angle in enumerate(self._init_position)})
        elif action_id == 1:
            self._set_joint_position({6: 0.8})
            self._set_ee_in_cartesian([0.8, 0, 1.065], rotation=[-90, 0, 180], n_splits=50)
            self._set_ee_in_cartesian([0.4, 0, 1.065], rotation=[-90, 0, 180], n_splits=50)
            self._set_ee_in_cartesian([0.8, 0, 1.065], rotation=[-90, 0, 180], n_splits=50)
            self._set_joint_position({i: angle for i, angle in enumerate(self._init_position)})
        elif action_id == 2:
            self._set_joint_position({6: 0.8})
            self._set_ee_in_cartesian([0.6, -0.2, 1.065], rotation=[0, 0, 180], n_splits=50)
            self._set_ee_in_cartesian([0.6, 0.2, 1.065], rotation=[0, 0, 180], n_splits=50)
            self._set_ee_in_cartesian([0.6, -0.2, 1.065], rotation=[0, 0, 180], n_splits=50)
            self._set_joint_position({i: angle for i, angle in enumerate(self._init_position)})
        elif action_id == 3:
            self._set_joint_position({6: 0.8})
            self._set_ee_in_cartesian([0.6, 0.2, 1.065], rotation=[0, 0, 180], n_splits=50)
            self._set_ee_in_cartesian([0.6, -0.2, 1.065], rotation=[0, 0, 180], n_splits=50)
            self._set_ee_in_cartesian([0.6, 0.2, 1.065], rotation=[0, 0, 180], n_splits=50)
            self._set_joint_position({i: angle for i, angle in enumerate(self._init_position)})


def collect(idx, N, save_dir):
    env = Hw1Env(render_mode="offscreen")
    positions = torch.zeros(N, 2, dtype=torch.float)
    actions = torch.zeros(N, dtype=torch.uint8)
    imgs_before = torch.zeros(N, 3, 128, 128, dtype=torch.uint8)
    imgs_after = torch.zeros(N, 3, 128, 128, dtype=torch.uint8)
    for i in range(N):
        env.reset()
        _, imgs_before[i] = env.state()
        action_id = np.random.randint(4)
        env.step(action_id)
        obj_pos, pixels = env.state()
        positions[i] = torch.tensor(obj_pos)
        actions[i] = action_id
        imgs_after[i] = pixels
        env.reset()
        if i % 10 == 0:
            print(f"thread {idx} at sample {i}")
    torch.save(positions, os.path.join(save_dir, f"positions_{idx}.pt"))
    torch.save(actions, os.path.join(save_dir, f"actions_{idx}.pt"))
    torch.save(imgs_before, os.path.join(save_dir, f"imgs_before_{idx}.pt"))
    torch.save(imgs_after, os.path.join(save_dir, f"imgs_after_{idx}.pt"))


class PushingDataset(Dataset):
    def __init__(self, data_dir):
        self.samples = []
        if not os.path.exists(data_dir):
            raise FileNotFoundError(f"Directory {data_dir} does not exist.")

        i = 0
        while True:
            if not os.path.exists(os.path.join(data_dir, f"positions_{i}.pt")):
                break
            pos_data = torch.load(os.path.join(data_dir, f"positions_{i}.pt"))
            action_data = torch.load(os.path.join(data_dir, f"actions_{i}.pt"))
            img_data_before = torch.load(os.path.join(data_dir, f"imgs_before_{i}.pt"))
            img_data_after = torch.load(os.path.join(data_dir, f"imgs_after_{i}.pt"))

            for j in range(1, len(pos_data)):
                self.samples.append({
                    'img_before': img_data_before[j],
                    'action': action_data[j],
                    'pos_after': pos_data[j],
                    'img_after': img_data_after[j]
                })
            i += 1
        print(f"Loaded {len(self.samples)} samples from {data_dir}")
        print(self.samples[0]['img_before'].shape, self.samples[0]['action'].shape, self.samples[0]['pos_after'].shape,
              self.samples[0]['img_after'].shape)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        return {
            'img_before': sample['img_before'].float() / 255.0,
            'action': sample['action'],
            'pos_after': sample['pos_after'],
            'img_after': sample['img_after'].float() / 255.0
        }


if __name__ == "__main__":
    n_threads = 4

    # Train configurations
    train_directory = "DATA_SAMPLES"
    n_train_samples_per_thread = 250

    # Test configurations
    test_directory = "TEST_DATA_SAMPLES"
    n_test_samples_per_thread = 50  # Usually you want a smaller fraction for testing

    tr_pospred_mlp = True
    tr_pospred_cnn = True
    tr_impred_vae = False

    multiprocessing.set_start_method('spawn', force=True)

    ### 1. Collect Training Data ###
    if not os.path.exists(train_directory):
        os.makedirs(train_directory)
        processes = []
        print("Starting training data collection...")
        for i in range(n_threads):
            p = Process(target=collect, args=(i, n_train_samples_per_thread + 1, train_directory))
            p.start()
            processes.append(p)
        for p in processes:
            p.join()
        print("Training data collection complete.")
    else:
        print(f"Found existing data in {train_directory}, skipping training collection.")

    ### 2. Collect Testing Data ###
    if not os.path.exists(test_directory):
        os.makedirs(test_directory)
        processes = []
        print("Starting testing data collection...")
        for i in range(n_threads):
            p = Process(target=collect, args=(i, n_test_samples_per_thread + 1, test_directory))
            p.start()
            processes.append(p)
        for p in processes:
            p.join()
        print("Testing data collection complete.")
    else:
        print(f"Found existing data in {test_directory}, skipping testing collection.")