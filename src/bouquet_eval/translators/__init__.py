# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Optional, opt-in translator adapters for non-chat / non-vLLM backends.

These are imported lazily via the CLI's ``--translator pkg.mod:Name`` flag (or
directly in your own Python code) and are not re-exported from the top-level
``bouquet_eval`` namespace. Each adapter pulls in its own heavy deps only when
the class is actually instantiated, so importing this subpackage stays cheap.
"""
