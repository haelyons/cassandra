#!/bin/bash
# cloud-init runs this as root at first boot. It starts the spool that cassandra/lam.py drives the
# machine through: a script put in ~/spool/in/ is run as ubuntu, its output written to out/<job>.log
# and its exit code, once it has one, to out/<job>.code.
S=/home/ubuntu/spool
mkdir -p $S/in $S/run $S/out $S/code
cat > $S/runner.sh <<'EOF'
cd ~/spool
while true; do
  for f in in/*.sh; do
    [ -e "$f" ] || continue
    j=$(basename "$f" .sh)
    mv "$f" "run/$j.sh"
    # The code is written whole or not at all, so that a reader never takes an empty file for one.
    (bash "run/$j.sh" > "out/$j.log" 2>&1; echo $? > "out/$j.tmp"; mv "out/$j.tmp" "out/$j.code") &
  done
  sleep 2
done
EOF
chown -R ubuntu:ubuntu $S
systemd-run --unit=spool -p User=ubuntu -p WorkingDirectory=/home/ubuntu --setenv=HOME=/home/ubuntu /bin/bash $S/runner.sh
