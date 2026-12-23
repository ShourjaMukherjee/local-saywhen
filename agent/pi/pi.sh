#!/bin/sh
# pi with its config kept in this folder instead of ~/.pi/agent
here=$(cd "$(dirname "$0")" && pwd)
export PI_CODING_AGENT_DIR="$here/home" PI_OFFLINE=1
exec "$here/node_modules/.bin/pi" "$@"
