#!/usr/bin/env bash
# Start or stop the local MongoDB server. DuckDB is a file and needs no server.
set -e
cd "$(dirname "$0")"
mkdir -p data/mongo

case "$1" in
  start)
    pgrep -x mongod >/dev/null || mongod --dbpath data/mongo --port 27017 --bind_ip 127.0.0.1 --fork --logpath data/mongod.log --logappend --pidfilepath "$PWD/data/mongod.pid" >/dev/null
    echo "mongod running"
    ;;
  stop)
    # SIGTERM makes mongod shut down cleanly
    if [ -f data/mongod.pid ] && pid=$(cat data/mongod.pid) && kill "$pid" 2>/dev/null; then
      # wait for exit so an immediate restart does not see a dying mongod
      while kill -0 "$pid" 2>/dev/null; do sleep 0.2; done
      rm -f data/mongod.pid && echo "mongod stopped"
    else
      echo "mongod not running (or not started by this script)"
    fi
    ;;
  *)
    echo "usage: $0 start|stop" && exit 1
    ;;
esac
