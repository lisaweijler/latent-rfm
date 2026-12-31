# Adapted from https://github.com/facebookresearch/flow_matching (examples/image/models/ema.py).
#
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# The original source code is licensed under the CC BY-NC 4.0 license
# (https://github.com/facebookresearch/flow_matching/blob/main/LICENSE). This file is
# therefore not covered by the MIT license of this repository.
# Changes: _assert_shadow_alignment, get_ema_model_state_dict, trainable_param_names.

import torch


class EMA(torch.nn.Module):
    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        super().__init__()
        self.model = model
        self.decay = decay

        # Put this in a buffer so that it gets included in the state dict
        self.register_buffer("num_updates", torch.tensor(0))

        self.trainable_param_names = [
            name for name, p in model.named_parameters() if p.requires_grad
        ]
        self.shadow_params = torch.nn.ParameterList(
            [
                torch.nn.Parameter(p.clone().detach(), requires_grad=False)
                for _, p in model.named_parameters()
                if p.requires_grad
            ]
        )
        self.backup_params = []

    def _get_trainable_params(self):
        return [p for p in self.model.parameters() if p.requires_grad]

    def _assert_shadow_alignment(self):
        n_params = len(self._get_trainable_params())
        n_shadow = len(self.shadow_params)
        if n_params != n_shadow:
            raise RuntimeError(
                f"EMA parameter mismatch: {n_params} trainable params vs {n_shadow} shadow params"
            )

    def train(self, mode: bool):
        if self.training and not mode:
            # Switching from train mode to eval mode.  Backup the model parameters and
            # overwrite with shadow params
            self.backup()
            self.copy_to_model()
        elif not self.training and mode:
            # Switching from eval to train mode.  Restore the `backup_params`
            self.restore_to_model()
        super().train(mode)

    def update_ema(self):
        self.num_updates += 1
        num_updates = self.num_updates.item()
        decay = min(self.decay, (1 + num_updates) / (10 + num_updates))
        with torch.no_grad():
            self._assert_shadow_alignment()
            params = self._get_trainable_params()
            for shadow, param in zip(self.shadow_params, params):
                shadow.sub_((1 - decay) * (shadow - param))

    def copy_to_model(self):
        # copy the shadow (ema) parameters to the model
        with torch.no_grad():
            self._assert_shadow_alignment()
            params = self._get_trainable_params()
            for shadow, param in zip(self.shadow_params, params):
                param.data.copy_(shadow.data)

    def backup(self):
        # Backup the current model parameters
        with torch.no_grad():
            params = self._get_trainable_params()
            self._assert_shadow_alignment()
            if len(self.backup_params) > 0:
                for p, b in zip(params, self.backup_params):
                    b.data.copy_(p.data)
            else:
                self.backup_params = [param.detach().clone() for param in params]

    def restore_to_model(self):
        # Restores the backed up parameters to the model.
        with torch.no_grad():
            params = self._get_trainable_params()
            if len(self.backup_params) != len(params):
                raise RuntimeError(
                    f"EMA restore mismatch: {len(params)} params vs {len(self.backup_params)} backups"
                )
            for param, backup in zip(params, self.backup_params):
                param.data.copy_(backup.data)

    def get_ema_model_state_dict(self):
        """Return full model state dict with trainable params replaced by EMA values."""
        model_state = self.model.state_dict()
        for name, shadow in zip(self.trainable_param_names, self.shadow_params):
            model_state[name] = shadow.detach().clone()
        return model_state
