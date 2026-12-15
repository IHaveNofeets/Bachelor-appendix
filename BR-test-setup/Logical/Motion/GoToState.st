
(*  *)
FUNCTION GoToState
	IF newState = state1 THEN
		IF canDoState1 THEN
			GoToState := state1;
		ELSIF canDoState2 THEN
			GoToState := state2;
		ELSE
			GoToState := fallBackState;
		END_IF;
		RETURN;
			
	ELSIF newState = state2 THEN 
		IF canDoState2 THEN
			GoToState := state2;
		ELSIF canDoState1 THEN
			GoToState := state1;
		ELSE
			GoToState := fallBackState;
		END_IF;
		RETURN;
	END_IF;
	
	GoToState := newState;
	
END_FUNCTION
