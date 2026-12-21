#!/usr/bin/env python3
"""
 Copyright (C) 2018-2021 Intel Corporation

 Licensed under the Apache License, Version 2.0 (the "License");
 you may not use this file except in compliance with the License.
 You may obtain a copy of the License at

      http://www.apache.org/licenses/LICENSE-2.0

 Unless required by applicable law or agreed to in writing, software
 distributed under the License is distributed on an "AS IS" BASIS,
 WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 See the License for the specific language governing permissions and
 limitations under the License.
"""
import sys

from openvino import Core


def param_to_string(metric):
    if isinstance(metric, (list, tuple)):
        return ", ".join([str(val) for val in metric])
    elif isinstance(metric, dict):
        str_param_repr = ""
        for k, v in metric.items():
            str_param_repr += f"{k}: {v}\n"
        return str_param_repr
    else:
        return str(metric)


def main():
    core = Core()
    print("Available devices:")
    for device in core.available_devices:
        print(f"\tDevice: {device}")
        print("\tProperties:")
        for name in core.get_property(device, "SUPPORTED_PROPERTIES"):
            if name == "SUPPORTED_PROPERTIES":
                continue
            try:
                value = core.get_property(device, name)
                print(f"\t\t{name}: {param_to_string(value)}")
            except TypeError:
                print(f"\t\t{name}: UNSUPPORTED TYPE")
            except RuntimeError as exc:
                print(f"\t\t{name}: {exc}")

if __name__ == '__main__':
    sys.exit(main() or 0)
