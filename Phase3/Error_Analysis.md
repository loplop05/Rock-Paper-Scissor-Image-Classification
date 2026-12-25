# Error analysis

Earlier development reported 67/90 test accuracy. This revised test subset is not claimed completely untouched. No current candidate was ranked using test metrics.

Errors: 40/90. Confusion directions: [(('scissors', 'paper'), 24), (('paper', 'rock'), 7), (('scissors', 'rock'), 5), (('rock', 'paper'), 4)].

Confidence is uncalibrated softmax, not a guarantee. Possible causes (hypotheses): unseen poses, CGI asset differences, silhouette similarity, small 64x64 finger details. Real-photo performance has not been measured.

| File | Actual | Predicted | Softmax |
|---|---|---|---|
| phase3_runtime_data/rps-test-set/paper/testpaper03-20.png | paper | rock | 0.7233 |
| phase3_runtime_data/rps-test-set/paper/testpaper03-02.png | paper | rock | 0.8716 |
| phase3_runtime_data/rps-test-set/paper/testpaper03-17.png | paper | rock | 0.7506 |
| phase3_runtime_data/rps-test-set/paper/testpaper03-22.png | paper | rock | 0.7080 |
| phase3_runtime_data/rps-test-set/paper/testpaper03-16.png | paper | rock | 0.7733 |
| phase3_runtime_data/rps-test-set/paper/testpaper03-23.png | paper | rock | 0.7158 |
| phase3_runtime_data/rps-test-set/paper/testpaper03-09.png | paper | rock | 0.8443 |
| phase3_runtime_data/rps-test-set/rock/testrock01-11.png | rock | paper | 0.7599 |
| phase3_runtime_data/rps-test-set/rock/testrock01-12.png | rock | paper | 0.8152 |
| phase3_runtime_data/rps-test-set/rock/testrock01-07.png | rock | paper | 0.6908 |
| phase3_runtime_data/rps-test-set/rock/testrock01-04.png | rock | paper | 0.5888 |
| phase3_runtime_data/rps-test-set/scissors/testscissors03-04.png | scissors | rock | 0.6004 |
| phase3_runtime_data/rps-test-set/scissors/testscissors01-23.png | scissors | paper | 0.7112 |
| phase3_runtime_data/rps-test-set/scissors/testscissors01-04.png | scissors | paper | 0.9951 |
| phase3_runtime_data/rps-test-set/scissors/testscissors02-18.png | scissors | paper | 0.6696 |
| phase3_runtime_data/rps-test-set/scissors/testscissors03-17.png | scissors | paper | 0.6092 |
| phase3_runtime_data/rps-test-set/scissors/testscissors02-21.png | scissors | paper | 0.5203 |
| phase3_runtime_data/rps-test-set/scissors/testscissors04-13.png | scissors | paper | 0.6428 |
| phase3_runtime_data/rps-test-set/scissors/testscissors02-29.png | scissors | paper | 0.5537 |
| phase3_runtime_data/rps-test-set/scissors/testscissors03-01.png | scissors | paper | 0.5199 |
| phase3_runtime_data/rps-test-set/scissors/testscissors03-23.png | scissors | paper | 0.8255 |
| phase3_runtime_data/rps-test-set/scissors/testscissors02-28.png | scissors | paper | 0.5440 |
| phase3_runtime_data/rps-test-set/scissors/testscissors03-08.png | scissors | rock | 0.7841 |
| phase3_runtime_data/rps-test-set/scissors/testscissors02-16.png | scissors | paper | 0.8422 |
| phase3_runtime_data/rps-test-set/scissors/testscissors01-16.png | scissors | paper | 0.9459 |
| phase3_runtime_data/rps-test-set/scissors/testscissors01-07.png | scissors | paper | 0.9941 |
| phase3_runtime_data/rps-test-set/scissors/testscissors01-19.png | scissors | paper | 0.6049 |
| phase3_runtime_data/rps-test-set/scissors/testscissors03-13.png | scissors | rock | 0.7015 |
| phase3_runtime_data/rps-test-set/scissors/testscissors02-20.png | scissors | paper | 0.4958 |
| phase3_runtime_data/rps-test-set/scissors/testscissors03-15.png | scissors | rock | 0.6170 |
| phase3_runtime_data/rps-test-set/scissors/testscissors01-22.png | scissors | paper | 0.7252 |
| phase3_runtime_data/rps-test-set/scissors/testscissors02-15.png | scissors | paper | 0.8343 |
| phase3_runtime_data/rps-test-set/scissors/testscissors01-29.png | scissors | paper | 0.7158 |
| phase3_runtime_data/rps-test-set/scissors/testscissors01-09.png | scissors | paper | 0.9920 |
| phase3_runtime_data/rps-test-set/scissors/testscissors03-27.png | scissors | paper | 0.7849 |
| phase3_runtime_data/rps-test-set/scissors/testscissors02-08.png | scissors | paper | 0.7335 |
| phase3_runtime_data/rps-test-set/scissors/testscissors01-01.png | scissors | paper | 0.9951 |
| phase3_runtime_data/rps-test-set/scissors/testscissors03-05.png | scissors | rock | 0.6865 |
| phase3_runtime_data/rps-test-set/scissors/testscissors03-21.png | scissors | paper | 0.7842 |
| phase3_runtime_data/rps-test-set/scissors/testscissors04-08.png | scissors | paper | 0.7206 |