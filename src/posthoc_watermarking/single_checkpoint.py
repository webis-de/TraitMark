"""Use the collection checkpoint for single-document API batches."""

import sqlite3
from contextlib import closing
from functools import wraps

import click

from .batch_tracking import tracking_path
from .document_batches import checkpoint_signature, lock_checkpoint, prepare_checkpoint, remove_checkpoint


def checkpointed(function):
    @wraps(function)
    def wrapper(*args, **kwargs):
        if not kwargs.get('batch') or kwargs.get('prepared') is not None or kwargs.get('cancel'):
            return function(*args, **kwargs)
        if kwargs.get('max_candidate_sets', 1) > 1:
            raise click.UsageError('--batch cannot be combined with --max-candidate-sets greater than 1.')
        source = kwargs['input_file'].resolve()
        output = kwargs.get('output_file')
        if output is None:
            raise click.UsageError('--batch requires an output file.')
        output = output.resolve()
        state = tracking_path()
        options = {key: value for key, value in kwargs.items()
                   if key not in {'input_file', 'output_file', 'prepared', 'render', 'yes'}}
        signature = checkpoint_signature(function.__name__, source, output, options,
                                         [(source.name, source.read_text())])
        with lock_checkpoint(state):
            with closing(sqlite3.connect(state, timeout=0)) as db:
                prepare_checkpoint(db, signature, [output], output, kwargs.get('yes', False), options)
                result = function(*args, **{**kwargs, 'yes': True})
            remove_checkpoint(state)
        return result
    return wrapper
