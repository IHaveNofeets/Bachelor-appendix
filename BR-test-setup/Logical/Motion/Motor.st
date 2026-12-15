(* Axis sequencer: wraps MpAxisBasic the same way Camera.st wraps the vision component. *)
FUNCTION_BLOCK Motor
	IF EXIT_MOTOR THEN
		EXIT_MOTOR := FALSE;
		fbAxis.Power := FALSE;
		RETURN;
	END_IF;
	
	bIsHomed := fbAxis.IsHomed;
	bActive := fbAxis.Active;
	bAutoTuneDone := fbAxis.AutoTuneDone;
	bError := fbAxis.Error;
	StatusID := fbAxis.StatusID;

	fbAxis.MpLink := pAxis;
	fbAxis.Enable := enableMotor;
	fbAxis.Parameters := ADR(Parameters);
	Parameters.Velocity := Velocity;
	Parameters.Acceleration := Acceleration;
	Parameters.Deceleration := Deceleration;
	Parameters.AutoTune.Mode := AutoTuneMode;
	Parameters.AutoTune.Orientation := AutoTuneOrientation;
	Parameters.AutoTune.MaxCurrentPercent := AutoTuneMaxCurrentPercent;
	Parameters.AutoTune.MaxDistance := AutoTuneMaxDistance;
	Parameters.AutoTune.MaxPositionError := AutoTuneMaxPositionError;
	Parameters.AutoTune.SaveControllerSettings := AutoTuneSaveControllerSettings;

	CASE uState OF
		0: (* preinit *)
			motorIsReady := FALSE;
			IF initMotor THEN
				uState := 1;
			END_IF;

		1: (* wait for the axis to be ready, then power it on *)
			IF fbAxis.Info.ReadyToPowerOn AND fbAxis.Active THEN
				fbAxis.Power := TRUE;
				uState := 2;
			END_IF;

		2: (* home the axis if it isn't already *)
			IF fbAxis.IsHomed THEN
				fbAxis.Home := FALSE;
				uState := 3;
			ELSE
				fbAxis.Home := TRUE;
			END_IF;

		3: (* run autotune if requested *)
			IF doAutotune THEN
				fbAxis.AutoTune := TRUE;
				uState := 4;
			ELSE
				uState := 10;
			END_IF;

		4: (* wait for autotune to finish *)
			IF fbAxis.AutoTuneDone THEN
				fbAxis.AutoTune := FALSE;
				uState := 10;
			END_IF;

		10: (* ready: pass the move trigger through *)
			motorIsReady := TRUE;
			fbAxis.MoveVelocity := bMoveVelocity;
			IF fbAxis.Error THEN
				fbAxis.MoveVelocity := FALSE;
			END_IF;
	END_CASE;

	fbAxis();
END_FUNCTION_BLOCK
