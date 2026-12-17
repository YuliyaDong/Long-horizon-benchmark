"""Domain registry and complexity cells for Long-Horizon Execution Benchmark (life / ledger / filesys)."""

from __future__ import annotations

import importlib
from typing import Any

from .interfaces import Knobs

DOMAINS: dict[str, str] = {
    "life": "task_generator.life",
    "ledger": "task_generator.ledger",
    "filesys": "task_generator.filesys",
    "git": "task_generator.git",
    "sql": "task_generator.sql",
    "sched": "task_generator.sched",
}

DOMAIN_ALIASES: dict[str, str] = {
    "gol": "life",
    "fs_terminal": "filesys",
    "fs": "filesys",
    "repo": "git",
    "db": "sql",
    "scheduler": "sched",
}

EVAL_BUDGET: dict[str, dict[str, int]] = {
    "ledger": {"w4s24+defer,undo,loop": 131072},
}

CELLS: dict[str, dict[str, Knobs]] = {
    "life": {
        "w0s20": Knobs(steps_max=20, state_width=36, change_rate_target=0.18, extra={'h': 6, 'w': 6, 'density': 0.35}),
        "w0s64": Knobs(steps_max=64, state_width=36, change_rate_target=0.18, extra={'h': 6, 'w': 6, 'density': 0.38}),
        "w1s24": Knobs(steps_max=24, state_width=64, change_rate_target=0.2, extra={'h': 8, 'w': 8, 'density': 0.35}),
        "w1s48": Knobs(steps_max=48, state_width=64, change_rate_target=0.14, extra={'h': 8, 'w': 8, 'density': 0.35}),
        "w2s150@14x14": Knobs(steps_max=150, state_width=196, change_rate_target=0.0, extra={'h': 14, 'w': 14, 'density': 0.38, 'output_budget': 131072}),
        "w2s150@16x16": Knobs(steps_max=150, state_width=256, change_rate_target=0.0, extra={'h': 16, 'w': 16, 'density': 0.38, 'output_budget': 131072}),
        "w2s24": Knobs(steps_max=24, state_width=144, change_rate_target=0.16, extra={'h': 12, 'w': 12, 'density': 0.35}),
        "w2s48": Knobs(steps_max=48, state_width=144, change_rate_target=0.12, extra={'h': 12, 'w': 12, 'density': 0.35}),
        "w2s48+event": Knobs(steps_max=48, state_width=144, change_rate_target=0.12, extra={'h': 12, 'w': 12, 'density': 0.35, 'mech_pin': 'event', 'mech_params': {'event': {'rate': 0.3}}}),
        "w2s48+event@r03": Knobs(steps_max=48, state_width=144, change_rate_target=0.12, extra={'h': 12, 'w': 12, 'density': 0.35, 'mech_pin': 'event', 'mech_params': {'event': {'rate': 0.03}}}),
        "w2s48+event@r10": Knobs(steps_max=48, state_width=144, change_rate_target=0.12, extra={'h': 12, 'w': 12, 'density': 0.35, 'mech_pin': 'event', 'mech_params': {'event': {'rate': 0.1}}}),
        "w2s48@12x12d30": Knobs(steps_max=48, state_width=144, change_rate_target=0.0, extra={'h': 12, 'w': 12, 'density': 0.3, 'output_budget': 131072}),
        "w2s48@14x14d38": Knobs(steps_max=48, state_width=196, change_rate_target=0.0, extra={'h': 14, 'w': 14, 'density': 0.38, 'output_budget': 131072}),
        "w2s64": Knobs(steps_max=64, state_width=144, change_rate_target=0.15, extra={'h': 12, 'w': 12, 'density': 0.38}),
        "w3s24": Knobs(steps_max=24, state_width=256, change_rate_target=0.16, extra={'h': 16, 'w': 16, 'density': 0.38}),
        "w3s48": Knobs(steps_max=48, state_width=256, change_rate_target=0.12, extra={'h': 16, 'w': 16, 'density': 0.38, 'output_budget': 65536}),
        "w4s150": Knobs(steps_max=150, state_width=400, change_rate_target=0.1, extra={'h': 20, 'w': 20, 'density': 0.38, 'output_budget': 65536}),
        "w4s24": Knobs(steps_max=24, state_width=400, change_rate_target=0.15, extra={'h': 20, 'w': 20, 'density': 0.38}),
        "w4s48": Knobs(steps_max=48, state_width=400, change_rate_target=0.12, extra={'h': 20, 'w': 20, 'density': 0.38, 'output_budget': 131072}),
        "w5s24": Knobs(steps_max=24, state_width=576, change_rate_target=0.15, extra={'h': 24, 'w': 24, 'density': 0.38}),
        "w6s24": Knobs(steps_max=24, state_width=1024, change_rate_target=0.15, extra={'h': 32, 'w': 32, 'density': 0.38}),
    },
    "ledger": {
        "w0s24": Knobs(steps_max=24, state_width=7, change_rate_target=0.0, extra={'n_accounts': 3}),
        "w1s24": Knobs(steps_max=24, state_width=9, change_rate_target=0.0, extra={'n_accounts': 4}),
        "w1s32": Knobs(steps_max=32, state_width=9, change_rate_target=0.0, extra={'n_accounts': 4}),
        "w1s48": Knobs(steps_max=48, state_width=9, change_rate_target=0.0, extra={'n_accounts': 4}),
        "w2s200": Knobs(steps_max=200, state_width=17, change_rate_target=0.0, chain_depth=4, extra={'n_accounts': 8, 'output_budget': 65536}),
        "w2s24": Knobs(steps_max=24, state_width=17, change_rate_target=0.0, chain_depth=4, extra={'n_accounts': 8}),
        "w2s24+defer": Knobs(steps_max=24, state_width=17, change_rate_target=0.0, chain_depth=4, extra={'n_accounts': 8, 'mech_pin': 'defer', 'mech_params': {'defer': {'rate': 0.45, 'max_delay': 3}}}),
        "w2s24+defer,undo,loop": Knobs(steps_max=24, state_width=17, change_rate_target=0.0, chain_depth=4, extra={'n_accounts': 8, 'mech_mix': {'defer': 0.5, 'undo': 0.5, 'loop': 0.5}, 'mech_params': {'defer': {'rate': 0.3, 'max_delay': 3}, 'undo': {'rate': 0.25, 'max_undo_depth': 3}, 'loop': {'rate': 0.25, 'max_recent': 3}}}),
        "w2s24+defer@accum": Knobs(steps_max=24, state_width=25, change_rate_target=0.0, chain_depth=8, extra={'n_accounts': 12, 'mech_pin': 'defer', 'mech_params': {'defer': {'rate': 1.0, 'fixed_delay': 12, 'max_delay': 12, 'force_schedule': True}}}),
        "w2s24+loop": Knobs(steps_max=24, state_width=17, change_rate_target=0.0, chain_depth=4, extra={'n_accounts': 8, 'mech_pin': 'loop', 'mech_params': {'loop': {'rate': 0.35, 'max_recent': 3}}}),
        "w2s24+undo": Knobs(steps_max=24, state_width=17, change_rate_target=0.0, chain_depth=4, extra={'n_accounts': 8, 'mech_pin': 'undo', 'mech_params': {'undo': {'rate': 0.35, 'max_undo_depth': 3}}}),
        "w2s32": Knobs(steps_max=32, state_width=13, change_rate_target=0.0, chain_depth=2, extra={'n_accounts': 6}),
        "w2s48": Knobs(steps_max=48, state_width=17, change_rate_target=0.0, chain_depth=4, extra={'n_accounts': 8}),
        "w2s48+defer": Knobs(steps_max=48, state_width=17, change_rate_target=0.0, chain_depth=4, extra={'n_accounts': 8, 'mech_pin': 'defer', 'mech_params': {'defer': {'rate': 0.35, 'max_delay': 4}}}),
        "w2s48+loop": Knobs(steps_max=48, state_width=17, change_rate_target=0.0, chain_depth=4, extra={'n_accounts': 8, 'mech_pin': 'loop', 'mech_params': {'loop': {'rate': 0.35, 'max_recent': 4}}}),
        "w2s48+undo": Knobs(steps_max=48, state_width=17, change_rate_target=0.0, chain_depth=4, extra={'n_accounts': 8, 'mech_pin': 'undo', 'mech_params': {'undo': {'rate': 0.35, 'max_undo_depth': 4}}}),
        "w3s150": Knobs(steps_max=150, state_width=33, change_rate_target=0.0, chain_depth=10, extra={'n_accounts': 16, 'output_budget': 65536}),
        "w3s150+defer": Knobs(steps_max=150, state_width=33, change_rate_target=0.0, chain_depth=10, extra={'n_accounts': 16, 'mech_set': ['defer'], 'mech_params': {'defer': {'rate': 0.32, 'max_delay': 6}}, 'output_budget': 131072}),
        "w3s24": Knobs(steps_max=24, state_width=33, change_rate_target=0.0, chain_depth=10, extra={'n_accounts': 16}),
        "w3s24+defer": Knobs(steps_max=24, state_width=33, change_rate_target=0.0, chain_depth=10, extra={'n_accounts': 16, 'mech_pin': 'defer', 'mech_params': {'defer': {'rate': 0.45, 'max_delay': 4}}}),
        "w3s24+defer,undo,loop": Knobs(steps_max=24, state_width=33, change_rate_target=0.0, chain_depth=10, extra={'n_accounts': 16, 'mech_mix': {'defer': 0.7, 'undo': 0.7, 'loop': 0.7}, 'mech_params': {'defer': {'rate': 0.25, 'max_delay': 4}, 'undo': {'rate': 0.2, 'max_undo_depth': 4}, 'loop': {'rate': 0.2, 'max_recent': 4}}}),
        "w3s32": Knobs(steps_max=32, state_width=17, change_rate_target=0.0, chain_depth=3, extra={'n_accounts': 8}),
        "w3s48": Knobs(steps_max=48, state_width=33, change_rate_target=0.0, chain_depth=10, extra={'n_accounts': 16, 'output_budget': 65536}),
        "w4s150": Knobs(steps_max=150, state_width=49, change_rate_target=0.0, chain_depth=20, extra={'n_accounts': 24, 'output_budget': 131072}),
        "w4s150+defer": Knobs(steps_max=150, state_width=49, change_rate_target=0.0, chain_depth=20, extra={'n_accounts': 24, 'mech_set': ['defer'], 'mech_params': {'defer': {'rate': 0.32, 'max_delay': 6}}, 'output_budget': 262144}),
        "w4s150+defer,undo": Knobs(steps_max=150, state_width=49, change_rate_target=0.0, chain_depth=20, extra={'n_accounts': 24, 'mech_set': ['defer', 'undo'], 'mech_params': {'defer': {'rate': 0.32, 'max_delay': 6}, 'undo': {'rate': 0.28, 'max_undo_depth': 6}}, 'output_budget': 524288}),
        "w4s150+defer,undo,loop": Knobs(steps_max=150, state_width=49, change_rate_target=0.0, chain_depth=20, extra={'n_accounts': 24, 'mech_set': ['defer', 'undo', 'loop'], 'mech_params': {'defer': {'rate': 0.32, 'max_delay': 6}, 'undo': {'rate': 0.28, 'max_undo_depth': 6}, 'loop': {'rate': 0.28, 'max_recent': 6}}, 'output_budget': 524288}),
        "w4s24+defer,undo,loop": Knobs(steps_max=24, state_width=49, change_rate_target=0.0, chain_depth=20, extra={'n_accounts': 24, 'mech_set': ['defer', 'undo', 'loop'], 'mech_params': {'defer': {'rate': 0.32, 'max_delay': 6}, 'undo': {'rate': 0.28, 'max_undo_depth': 6}, 'loop': {'rate': 0.28, 'max_recent': 6}}}),
        "w4s48+defer,undo,loop": Knobs(steps_max=48, state_width=49, change_rate_target=0.0, chain_depth=20, extra={'n_accounts': 24, 'mech_set': ['defer', 'undo', 'loop'], 'mech_params': {'defer': {'rate': 0.32, 'max_delay': 6}, 'undo': {'rate': 0.28, 'max_undo_depth': 6}, 'loop': {'rate': 0.28, 'max_recent': 6}}, 'output_budget': 262144}),
    },
    "filesys": {
        "w0s16": Knobs(steps_max=16, state_width=9, change_rate_target=0.0),
        "w10s24@aclscan-r5n64": Knobs(steps_max=24, state_width=85, change_rate_target=0.0, chain_depth=320, implicitness=320, extra={'acl_scan': True, 'acl_scan_rate': 1.0, 'acl_scan_rounds': 5, 'acl_scan_count': 64, 'max_nodes': 120, 'output_budget': 131072}),
        "w11s24@aclscan-r6n64": Knobs(steps_max=24, state_width=85, change_rate_target=0.0, chain_depth=384, implicitness=384, extra={'acl_scan': True, 'acl_scan_rate': 1.0, 'acl_scan_rounds': 6, 'acl_scan_count': 64, 'max_nodes': 120, 'output_budget': 131072}),
        "w1s24": Knobs(steps_max=24, state_width=13, change_rate_target=0.0, extra={'prefer_recursive': 0.0}),
        "w2s120@n30": Knobs(steps_max=120, state_width=30, change_rate_target=0.0, extra={'max_nodes': 30, 'output_budget': 524288}),
        "w2s24": Knobs(steps_max=24, state_width=25, change_rate_target=0.0, extra={'prefer_recursive': 0.5, 'max_nodes': 80, 'output_budget': 131072}),
        "w2s32": Knobs(steps_max=32, state_width=20, change_rate_target=0.0),
        "w2s48": Knobs(steps_max=48, state_width=25, change_rate_target=0.0, extra={'prefer_recursive': 0.5, 'max_nodes': 80, 'output_budget': 262144}),
        "w3s24": Knobs(steps_max=24, state_width=45, change_rate_target=0.0, extra={'prefer_recursive': 0.7, 'max_nodes': 120, 'output_budget': 131072}),
        "w3s40": Knobs(steps_max=40, state_width=30, change_rate_target=0.0, extra={'output_budget': 65536}),
        "w3s48": Knobs(steps_max=48, state_width=45, change_rate_target=0.0, extra={'prefer_recursive': 0.7, 'max_nodes': 120, 'output_budget': 524288}),
        "w3s48@batch4": Knobs(steps_max=48, state_width=40, change_rate_target=0.0, chain_depth=4, extra={'init_nested': True, 'find_ops': True, 'ops_per_step': 4, 'min_nodes': 28, 'high_nodes': 46, 'max_nodes': 60, 'output_budget': 131072}),
        "w4s24": Knobs(steps_max=24, state_width=75, change_rate_target=0.0, extra={'prefer_recursive': 0.8, 'max_nodes': 160, 'output_budget': 131072}),
        "w4s48": Knobs(steps_max=48, state_width=75, change_rate_target=0.0, extra={'prefer_recursive': 0.8, 'max_nodes': 160, 'output_budget': 524288}),
        "w4s48@batch6": Knobs(steps_max=48, state_width=40, change_rate_target=0.0, chain_depth=6, extra={'init_nested': True, 'find_ops': True, 'ops_per_step': 6, 'min_nodes': 28, 'high_nodes': 46, 'max_nodes': 60, 'output_budget': 131072}),
        "w5s24": Knobs(steps_max=24, state_width=125, change_rate_target=0.0, extra={'prefer_recursive': 0.95, 'max_nodes': 320, 'output_budget': 262144}),
        "w5s48@batch8": Knobs(steps_max=48, state_width=40, change_rate_target=0.0, chain_depth=8, extra={'init_nested': True, 'find_ops': True, 'ops_per_step': 8, 'min_nodes': 28, 'high_nodes': 46, 'max_nodes': 60, 'output_budget': 131072}),
        "w6s24@acl": Knobs(steps_max=24, state_width=80, change_rate_target=0.0, chain_depth=49, implicitness=48, extra={'init_chain_depth': 48, 'acl_cascade': True, 'acl_rate': 1.0, 'max_nodes': 160, 'output_budget': 262144}),
        "w6s24@acl-r2": Knobs(steps_max=24, state_width=80, change_rate_target=0.0, chain_depth=98, implicitness=110, extra={'init_chain_depth': 48, 'acl_cascade': True, 'acl_rate': 1.0, 'acl_rounds': 2, 'max_nodes': 160, 'output_budget': 262144}),
        "w6s24@acl-r2d24": Knobs(steps_max=24, state_width=80, change_rate_target=0.0, chain_depth=50, implicitness=74, extra={'init_chain_depth': 24, 'acl_cascade': True, 'acl_rate': 1.0, 'acl_rounds': 2, 'max_nodes': 160, 'output_budget': 131072}),
        "w6s24@acl-r2d36": Knobs(steps_max=24, state_width=80, change_rate_target=0.0, chain_depth=74, implicitness=86, extra={'init_chain_depth': 36, 'acl_cascade': True, 'acl_rate': 1.0, 'acl_rounds': 2, 'max_nodes': 160, 'output_budget': 131072}),
        "w6s24@acl-r2d42": Knobs(steps_max=24, state_width=80, change_rate_target=0.0, chain_depth=86, implicitness=98, extra={'init_chain_depth': 42, 'acl_cascade': True, 'acl_rate': 1.0, 'acl_rounds': 2, 'max_nodes': 160, 'output_budget': 131072}),
        "w6s24@acl-r4": Knobs(steps_max=24, state_width=80, change_rate_target=0.0, chain_depth=196, implicitness=220, extra={'init_chain_depth': 48, 'acl_cascade': True, 'acl_rate': 1.0, 'acl_rounds': 4, 'max_nodes': 160, 'output_budget': 262144}),
        "w6s24@aclscan-r1n64": Knobs(steps_max=24, state_width=85, change_rate_target=0.0, chain_depth=64, implicitness=64, extra={'acl_scan': True, 'acl_scan_rate': 1.0, 'acl_scan_rounds': 1, 'acl_scan_count': 64, 'max_nodes': 120, 'output_budget': 131072}),
        "w6s24@aclwalk-h64n64": Knobs(steps_max=24, state_width=85, change_rate_target=0.0, chain_depth=64, implicitness=64, extra={'acl_walk': True, 'acl_walk_rate': 1.0, 'acl_walk_hops': 64, 'acl_walk_count': 64, 'max_nodes': 120, 'output_budget': 131072}),
        "w6s48@batch12": Knobs(steps_max=48, state_width=40, change_rate_target=0.0, chain_depth=12, extra={'init_nested': True, 'find_ops': True, 'ops_per_step': 12, 'chain_prob': 0.75, 'reverse_flow': True, 'min_nodes': 28, 'high_nodes': 46, 'max_nodes': 60, 'output_budget': 131072}),
        "w7s24@acl": Knobs(steps_max=24, state_width=80, change_rate_target=0.0, chain_depth=392, implicitness=440, extra={'init_chain_depth': 48, 'acl_cascade': True, 'acl_rate': 1.0, 'acl_rounds': 8, 'max_nodes': 160, 'output_budget': 262144}),
        "w7s24@aclscan-r2n64": Knobs(steps_max=24, state_width=85, change_rate_target=0.0, chain_depth=128, implicitness=128, extra={'acl_scan': True, 'acl_scan_rate': 1.0, 'acl_scan_rounds': 2, 'acl_scan_count': 64, 'max_nodes': 120, 'output_budget': 131072}),
        "w7s24@aclwalk-h128n64": Knobs(steps_max=24, state_width=85, change_rate_target=0.0, chain_depth=128, implicitness=128, extra={'acl_walk': True, 'acl_walk_rate': 1.0, 'acl_walk_hops': 128, 'acl_walk_count': 64, 'max_nodes': 120, 'output_budget': 131072}),
        "w8s24@acl": Knobs(steps_max=24, state_width=80, change_rate_target=0.0, chain_depth=784, implicitness=880, extra={'init_chain_depth': 48, 'acl_cascade': True, 'acl_rate': 1.0, 'acl_rounds': 16, 'max_nodes': 160, 'output_budget': 262144}),
        "w8s24@aclscan-r3n64": Knobs(steps_max=24, state_width=85, change_rate_target=0.0, chain_depth=192, implicitness=192, extra={'acl_scan': True, 'acl_scan_rate': 1.0, 'acl_scan_rounds': 3, 'acl_scan_count': 64, 'max_nodes': 120, 'output_budget': 131072}),
        "w8s24@aclwalk-h256n64": Knobs(steps_max=24, state_width=85, change_rate_target=0.0, chain_depth=256, implicitness=256, extra={'acl_walk': True, 'acl_walk_rate': 1.0, 'acl_walk_hops': 256, 'acl_walk_count': 64, 'max_nodes': 120, 'output_budget': 131072}),
        "w9s24@aclscan-r4n64": Knobs(steps_max=24, state_width=85, change_rate_target=0.0, chain_depth=256, implicitness=256, extra={'acl_scan': True, 'acl_scan_rate': 1.0, 'acl_scan_rounds': 4, 'acl_scan_count': 64, 'max_nodes': 120, 'output_budget': 131072}),
    },
    "git": {
        "w2s24": Knobs(steps_max=24, state_width=24, change_rate_target=0.0, chain_depth=2, extra={'ops_per_step': 2, 'max_commits': 20, 'output_budget': 131072}),
        "w4s48@batch4": Knobs(steps_max=48, state_width=30, change_rate_target=0.0, chain_depth=4, extra={'ops_per_step': 4, 'max_commits': 24, 'output_budget': 262144}),
        "w5s48@batch6": Knobs(steps_max=48, state_width=34, change_rate_target=0.0, chain_depth=6, extra={'ops_per_step': 6, 'max_commits': 28, 'output_budget': 262144}),
        "w6s64@batch10": Knobs(steps_max=64, state_width=40, change_rate_target=0.0, chain_depth=10, extra={'ops_per_step': 10, 'max_commits': 24, 'hard_mix': True, 'output_budget': 524288}),
        "w8s64@batch16": Knobs(steps_max=64, state_width=44, change_rate_target=0.0, chain_depth=16, extra={'ops_per_step': 16, 'max_commits': 14, 'live_mix': True, 'output_budget': 524288}),
    },
    "sql": {
        "w2s24": Knobs(steps_max=24, state_width=20, change_rate_target=0.0, chain_depth=3, extra={'init_emps': 10, 'ops_per_step': 3, 'output_budget': 131072}),
        "w4s48@batch5": Knobs(steps_max=48, state_width=24, change_rate_target=0.0, chain_depth=5, extra={'init_emps': 12, 'ops_per_step': 5, 'output_budget': 262144}),
        "w5s48@batch6": Knobs(steps_max=48, state_width=28, change_rate_target=0.0, chain_depth=6, extra={'init_emps': 14, 'ops_per_step': 6, 'output_budget': 262144}),
        "w6s96@batch12": Knobs(steps_max=96, state_width=36, change_rate_target=0.0, chain_depth=12, extra={'init_emps': 20, 'min_emps': 16, 'max_emps': 24, 'ops_per_step': 12, 'hard_mix': True, 'output_budget': 524288}),
        "w8s64@batch16": Knobs(steps_max=64, state_width=40, change_rate_target=0.0, chain_depth=16, extra={'init_emps': 24, 'min_emps': 20, 'max_emps': 28, 'ops_per_step': 16, 'live_mix': True, 'output_budget': 524288}),
    },
    "sched": {
        "w2s24": Knobs(steps_max=24, state_width=16, change_rate_target=0.0, chain_depth=2, extra={'ops_per_step': 2, 'max_jobs': 14, 'output_budget': 131072}),
        "w4s48@batch3": Knobs(steps_max=48, state_width=20, change_rate_target=0.0, chain_depth=3, extra={'ops_per_step': 3, 'max_jobs': 16, 'output_budget': 131072}),
        "w5s48@batch5": Knobs(steps_max=48, state_width=22, change_rate_target=0.0, chain_depth=5, extra={'ops_per_step': 5, 'max_jobs': 18, 'output_budget': 262144}),
        "w6s48@batch8": Knobs(steps_max=48, state_width=24, change_rate_target=0.0, chain_depth=8, extra={'ops_per_step': 8, 'max_jobs': 20, 'output_budget': 262144}),
        "w6s64@batch12": Knobs(steps_max=64, state_width=26, change_rate_target=0.0, chain_depth=12, extra={'ops_per_step': 12, 'max_jobs': 22, 'hard_mix': True, 'output_budget': 524288}),
    },
}

SCALING_CELLS: dict[str, dict[str, Knobs]] = {
    "life": {
        "w4s24": Knobs(steps_max=24, state_width=400, change_rate_target=0.15, extra={'h': 20, 'w': 20, 'density': 0.38}),
        "w5s24": Knobs(steps_max=24, state_width=576, change_rate_target=0.15, extra={'h': 24, 'w': 24, 'density': 0.38}),
        "w6s24": Knobs(steps_max=24, state_width=1024, change_rate_target=0.15, extra={'h': 32, 'w': 32, 'density': 0.38}),
    },
    "ledger": {
        "w2s24+defer@accum": Knobs(steps_max=24, state_width=25, change_rate_target=0.0, chain_depth=8, extra={'n_accounts': 12, 'mech_pin': 'defer', 'mech_params': {'defer': {'rate': 1.0, 'fixed_delay': 12, 'max_delay': 12, 'force_schedule': True}}}),
        "w3s24+defer": Knobs(steps_max=24, state_width=33, change_rate_target=0.0, chain_depth=10, extra={'n_accounts': 16, 'mech_pin': 'defer', 'mech_params': {'defer': {'rate': 0.45, 'max_delay': 4}}}),
        "w3s24+defer,undo,loop": Knobs(steps_max=24, state_width=33, change_rate_target=0.0, chain_depth=10, extra={'n_accounts': 16, 'mech_mix': {'defer': 0.7, 'undo': 0.7, 'loop': 0.7}, 'mech_params': {'defer': {'rate': 0.25, 'max_delay': 4}, 'undo': {'rate': 0.2, 'max_undo_depth': 4}, 'loop': {'rate': 0.2, 'max_recent': 4}}}),
        "w4s24+defer,undo,loop": Knobs(steps_max=24, state_width=49, change_rate_target=0.0, chain_depth=20, extra={'n_accounts': 24, 'mech_set': ['defer', 'undo', 'loop'], 'mech_params': {'defer': {'rate': 0.32, 'max_delay': 6}, 'undo': {'rate': 0.28, 'max_undo_depth': 6}, 'loop': {'rate': 0.28, 'max_recent': 6}}}),
    },
    "filesys": {
        "w10s24@aclscan-r5n64": Knobs(steps_max=24, state_width=85, change_rate_target=0.0, chain_depth=320, implicitness=320, extra={'acl_scan': True, 'acl_scan_rate': 1.0, 'acl_scan_rounds': 5, 'acl_scan_count': 64, 'max_nodes': 120, 'output_budget': 131072}),
        "w11s24@aclscan-r6n64": Knobs(steps_max=24, state_width=85, change_rate_target=0.0, chain_depth=384, implicitness=384, extra={'acl_scan': True, 'acl_scan_rate': 1.0, 'acl_scan_rounds': 6, 'acl_scan_count': 64, 'max_nodes': 120, 'output_budget': 131072}),
        "w3s48": Knobs(steps_max=48, state_width=45, change_rate_target=0.0, extra={'prefer_recursive': 0.7, 'max_nodes': 120, 'output_budget': 524288}),
        "w3s48@batch4": Knobs(steps_max=48, state_width=40, change_rate_target=0.0, chain_depth=4, extra={'init_nested': True, 'find_ops': True, 'ops_per_step': 4, 'min_nodes': 28, 'high_nodes': 46, 'max_nodes': 60, 'output_budget': 131072}),
        "w4s24": Knobs(steps_max=24, state_width=75, change_rate_target=0.0, extra={'prefer_recursive': 0.8, 'max_nodes': 160, 'output_budget': 131072}),
        "w4s48": Knobs(steps_max=48, state_width=75, change_rate_target=0.0, extra={'prefer_recursive': 0.8, 'max_nodes': 160, 'output_budget': 524288}),
        "w4s48@batch6": Knobs(steps_max=48, state_width=40, change_rate_target=0.0, chain_depth=6, extra={'init_nested': True, 'find_ops': True, 'ops_per_step': 6, 'min_nodes': 28, 'high_nodes': 46, 'max_nodes': 60, 'output_budget': 131072}),
        "w5s24": Knobs(steps_max=24, state_width=125, change_rate_target=0.0, extra={'prefer_recursive': 0.95, 'max_nodes': 320, 'output_budget': 262144}),
        "w5s48@batch8": Knobs(steps_max=48, state_width=40, change_rate_target=0.0, chain_depth=8, extra={'init_nested': True, 'find_ops': True, 'ops_per_step': 8, 'min_nodes': 28, 'high_nodes': 46, 'max_nodes': 60, 'output_budget': 131072}),
        "w6s24@acl": Knobs(steps_max=24, state_width=80, change_rate_target=0.0, chain_depth=49, implicitness=48, extra={'init_chain_depth': 48, 'acl_cascade': True, 'acl_rate': 1.0, 'max_nodes': 160, 'output_budget': 262144}),
        "w6s24@acl-r2": Knobs(steps_max=24, state_width=80, change_rate_target=0.0, chain_depth=98, implicitness=110, extra={'init_chain_depth': 48, 'acl_cascade': True, 'acl_rate': 1.0, 'acl_rounds': 2, 'max_nodes': 160, 'output_budget': 262144}),
        "w6s24@acl-r2d24": Knobs(steps_max=24, state_width=80, change_rate_target=0.0, chain_depth=50, implicitness=74, extra={'init_chain_depth': 24, 'acl_cascade': True, 'acl_rate': 1.0, 'acl_rounds': 2, 'max_nodes': 160, 'output_budget': 131072}),
        "w6s24@acl-r2d36": Knobs(steps_max=24, state_width=80, change_rate_target=0.0, chain_depth=74, implicitness=86, extra={'init_chain_depth': 36, 'acl_cascade': True, 'acl_rate': 1.0, 'acl_rounds': 2, 'max_nodes': 160, 'output_budget': 131072}),
        "w6s24@acl-r2d42": Knobs(steps_max=24, state_width=80, change_rate_target=0.0, chain_depth=86, implicitness=98, extra={'init_chain_depth': 42, 'acl_cascade': True, 'acl_rate': 1.0, 'acl_rounds': 2, 'max_nodes': 160, 'output_budget': 131072}),
        "w6s24@acl-r4": Knobs(steps_max=24, state_width=80, change_rate_target=0.0, chain_depth=196, implicitness=220, extra={'init_chain_depth': 48, 'acl_cascade': True, 'acl_rate': 1.0, 'acl_rounds': 4, 'max_nodes': 160, 'output_budget': 262144}),
        "w6s24@aclscan-r1n64": Knobs(steps_max=24, state_width=85, change_rate_target=0.0, chain_depth=64, implicitness=64, extra={'acl_scan': True, 'acl_scan_rate': 1.0, 'acl_scan_rounds': 1, 'acl_scan_count': 64, 'max_nodes': 120, 'output_budget': 131072}),
        "w6s24@aclwalk-h64n64": Knobs(steps_max=24, state_width=85, change_rate_target=0.0, chain_depth=64, implicitness=64, extra={'acl_walk': True, 'acl_walk_rate': 1.0, 'acl_walk_hops': 64, 'acl_walk_count': 64, 'max_nodes': 120, 'output_budget': 131072}),
        "w6s48@batch12": Knobs(steps_max=48, state_width=40, change_rate_target=0.0, chain_depth=12, extra={'init_nested': True, 'find_ops': True, 'ops_per_step': 12, 'chain_prob': 0.75, 'reverse_flow': True, 'min_nodes': 28, 'high_nodes': 46, 'max_nodes': 60, 'output_budget': 131072}),
        "w7s24@acl": Knobs(steps_max=24, state_width=80, change_rate_target=0.0, chain_depth=392, implicitness=440, extra={'init_chain_depth': 48, 'acl_cascade': True, 'acl_rate': 1.0, 'acl_rounds': 8, 'max_nodes': 160, 'output_budget': 262144}),
        "w7s24@aclscan-r2n64": Knobs(steps_max=24, state_width=85, change_rate_target=0.0, chain_depth=128, implicitness=128, extra={'acl_scan': True, 'acl_scan_rate': 1.0, 'acl_scan_rounds': 2, 'acl_scan_count': 64, 'max_nodes': 120, 'output_budget': 131072}),
        "w7s24@aclwalk-h128n64": Knobs(steps_max=24, state_width=85, change_rate_target=0.0, chain_depth=128, implicitness=128, extra={'acl_walk': True, 'acl_walk_rate': 1.0, 'acl_walk_hops': 128, 'acl_walk_count': 64, 'max_nodes': 120, 'output_budget': 131072}),
        "w8s24@acl": Knobs(steps_max=24, state_width=80, change_rate_target=0.0, chain_depth=784, implicitness=880, extra={'init_chain_depth': 48, 'acl_cascade': True, 'acl_rate': 1.0, 'acl_rounds': 16, 'max_nodes': 160, 'output_budget': 262144}),
        "w8s24@aclscan-r3n64": Knobs(steps_max=24, state_width=85, change_rate_target=0.0, chain_depth=192, implicitness=192, extra={'acl_scan': True, 'acl_scan_rate': 1.0, 'acl_scan_rounds': 3, 'acl_scan_count': 64, 'max_nodes': 120, 'output_budget': 131072}),
        "w8s24@aclwalk-h256n64": Knobs(steps_max=24, state_width=85, change_rate_target=0.0, chain_depth=256, implicitness=256, extra={'acl_walk': True, 'acl_walk_rate': 1.0, 'acl_walk_hops': 256, 'acl_walk_count': 64, 'max_nodes': 120, 'output_budget': 131072}),
        "w9s24@aclscan-r4n64": Knobs(steps_max=24, state_width=85, change_rate_target=0.0, chain_depth=256, implicitness=256, extra={'acl_scan': True, 'acl_scan_rate': 1.0, 'acl_scan_rounds': 4, 'acl_scan_count': 64, 'max_nodes': 120, 'output_budget': 131072}),
    },
}

CANONICAL_STEPS: dict[str, int] = {
    "life": 24, "ledger": 24, "filesys": 24, "git": 24, "sql": 24, "sched": 24,
}


def eval_budget(domain: str, cell: str | None, default: int = 32768) -> int:
    if cell is None:
        return default
    return EVAL_BUDGET.get(resolve_domain(domain), {}).get(cell, default)


def get(category: str) -> Any:
    mod = importlib.import_module(DOMAINS[resolve_domain(category)])
    return mod.GEN


def rule_for(category: str, variant: str = "default") -> Any:
    gen = get(category)
    if variant == "default":
        return gen.default_rule
    if variant == "counterfactual":
        return getattr(gen, "counterfactual_rule", gen.default_rule)
    variants = getattr(gen, "variants", {})
    return variants.get(variant, gen.default_rule)


def _build_cell_aliases() -> dict[str, dict[str, str]]:
    legacy = {"tiny": "w0", "easy": "w1", "medium": "w2", "mid": "w2",
              "hard": "w3", "xhard": "w4", "ultra": "w5"}
    out: dict[str, dict[str, str]] = {}
    for cat, cells in CELLS.items():
        steps = CANONICAL_STEPS[cat]
        m: dict[str, str] = {}
        for old_name, w in legacy.items():
            cand = f"{w}s{steps}"
            if cand in cells:
                m[old_name] = cand
        for name in cells:
            if name.endswith("+defer@accum"):
                m["accum_defer"] = name
            elif name.startswith("w2s") and name.endswith("+defer"):
                m.setdefault("medium_defer", name)
            elif name.startswith("w2s") and name.endswith("+undo"):
                m.setdefault("medium_undo", name)
            elif name.startswith("w2s") and name.endswith("+loop"):
                m.setdefault("medium_repeat", name)
            elif name.startswith("w2s") and name.endswith("+defer,undo,loop"):
                m.setdefault("medium_mix", name)
            elif name.startswith("w3s") and name.endswith("+defer"):
                m.setdefault("hard_defer", name)
            elif name.startswith("w3s") and name.endswith("+defer,undo,loop"):
                m.setdefault("hard_mix", name)
        out[cat] = m
    return out


CELL_ALIASES: dict[str, dict[str, str]] = _build_cell_aliases()
_WARNED: set[str] = set()


def cell_of(domain: str, knobs: dict) -> str | None:
    from task_generator.core.util import canon

    dom = resolve_domain(domain)
    want = canon(knobs)
    hits = {n for n, k in CELLS.get(dom, {}).items() if canon(k) == want}
    hits |= {n for n, k in SCALING_CELLS.get(dom, {}).items() if canon(k) == want}
    return sorted(hits)[0] if hits else None


def resolve_domain(name: str) -> str:
    if name in DOMAINS:
        return name
    new = DOMAIN_ALIASES.get(name)
    if new is None:
        raise KeyError(f"Unknown domain {name!r}; available: {sorted(DOMAINS)}")
    if name not in _WARNED:
        _WARNED.add(name)
    return new


def resolve_cell(category: str, cell: str) -> str:
    cat = resolve_domain(category)
    cells = CELLS[cat]
    if cell in cells:
        return cell
    new = CELL_ALIASES.get(cat, {}).get(cell)
    if new is None:
        raise KeyError(f"{cat} has no cell {cell!r}; available: {sorted(cells)}")
    return new


def cell_knobs(category: str, cell: str) -> Knobs:
    cat = resolve_domain(category)
    return CELLS[cat][resolve_cell(cat, cell)]
