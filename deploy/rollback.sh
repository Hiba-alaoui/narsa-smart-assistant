#!/bin/bash
set -eu
exec "$(dirname "$0")/deploy.sh" rollback
