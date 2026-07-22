import json
import logging
import os
from os import PathLike
import shlex
import subprocess
from subprocess import CompletedProcess
from typing import Optional, Sequence, Union


def all_equal(iterable) -> bool:
    """ Returns true if all values in iterable are equal """
    return len(set(iterable)) <= 1

def await_input(prompt: str, is_valid_input) -> str:
    """ Repeatedly ask the user for input until it is valid. """
    response = input(prompt)
    while not is_valid_input(response):
        response = input(prompt)
    return response

def load_json(fpath: PathLike) -> dict:
    """ Load the given json file into a dict """
    with open(fpath, "r") as fp:
        return json.load(fp)

def mean(iterable) -> float:
    """ Returns the mean of the given iterable """
    if not hasattr(iterable, "__len__"):
        iterable = list(iterable)
    return sum(iterable) / len(iterable) if len(iterable) > 0 else 0

Command = Union[str, Sequence[Union[str, PathLike]]]


def run_command(cmd: Command, timeout: Optional[int] = None, dry: bool = False) -> CompletedProcess:
    """ Run the given command on the system and return the result """
    logging.debug(f"Running command: {cmd}")
    if dry:
        return CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    argv = shlex.split(cmd) if isinstance(cmd, str) else [os.fspath(arg) for arg in cmd]
    return subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
