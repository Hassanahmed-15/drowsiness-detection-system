# Documentation

| Item | File |
|---|---|
| System Engineering Document (latest version) | [`system_engineering/CS477_OEL_System_Engineering_Group_D1.pdf`](system_engineering/CS477_OEL_System_Engineering_Group_D1.pdf) (editable: [`.docx`](system_engineering/CS477_OEL_System_Engineering_Group_D1.docx)) |
| LED + buzzer alarm: circuit, wiring, settings, tests | [`hardware/LED_BUZZER_ALARM.md`](hardware/LED_BUZZER_ALARM.md) |
| Jetson GPU, frame rate, head-down / head-tilt alarms, latency | [`../embedded_sg6/HARDWARE_AND_GPU.md`](../embedded_sg6/HARDWARE_AND_GPU.md) |
| Jetson installation and running guide | [`../embedded_sg6/JETSON_DEPLOYMENT.md`](../embedded_sg6/JETSON_DEPLOYMENT.md) |
| Interfaces between the stages | [`../interfaces/`](../interfaces/), [`coordination/interface_dependency_tracker.md`](coordination/interface_dependency_tracker.md) |
| Meeting notes template | [`meetings/`](meetings/) |

## Figures

| Figure | Shows |
|---|---|
| [`fig_final_pipeline.png`](figures/fig_final_pipeline.png) | Final integrated system: SG1 to SG5, head-down / head-tilt monitors, screen and GPIO alarm |
| [`fig_led_buzzer_circuit.png`](figures/fig_led_buzzer_circuit.png) | Alarm circuit: pin 29, MOSFET, LED + active buzzer |
| [`fig_vehicle_alarm_schematic.png`](figures/fig_vehicle_alarm_schematic.png) | In-vehicle design: 24 V battery, 12 V buck powering the Jetson and the alarm, IRLZ44N on J12 pin 7, LED + 12 V piezo |
| [`fig_system_dataflow.png`](figures/fig_system_dataflow.png) | Data passed between the stages (midterm version) |
| [`fig_hardware_connections.png`](figures/fig_hardware_connections.png) | Jetson board connections (midterm version, buzzer then planned) |
| [`live_states_grid.png`](figures/live_states_grid.png), [`live_timeline.png`](figures/live_timeline.png) | Live run on the Jetson: states and score over time |
| [`jetson_desktop_full.jpg`](figures/jetson_desktop_full.jpg), [`jetson_terminal.jpg`](figures/jetson_terminal.jpg) | The system running on the Jetson |
